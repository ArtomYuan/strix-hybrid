#include "sx/format.h"
#include "sx/views.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const sx::Tensor* find_tensor(const sx::File& f, const std::string& name) {
    for (const auto& t : f.tensors) if (name == t.name) return &t;
    return nullptr;
}

__global__ void rmsnorm_kernel(const float* x, const float* w, float* y, int rows, int cols, float eps) {
    int r = blockIdx.x;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = x[r * cols + i];
        sum += v * v;
    }
    __shared__ float ssum[256];
    ssum[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(ssum[0] / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        y[r * cols + i] = x[r * cols + i] * inv * w[i];
    }
}

__global__ void int8_matvec_kernel(const int8_t* __restrict__ w,
                                   const __half* __restrict__ scales,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   int rows, int cols, int tokens) {
    int o = blockIdx.x;
    int t = blockIdx.y;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += (float)w[o * cols + i] * x[t * cols + i];
    }
    __shared__ float s[256];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[t * rows + o] = s[0] * __half2float(scales[o]);
}

void ref_matvec(const int8_t* w, const __half* scales, const float* x, float* y,
                int rows, int cols, int tokens) {
    for (int t = 0; t < tokens; ++t) {
        for (int o = 0; o < rows; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < cols; ++i) acc += (float)w[o * cols + i] * x[t * cols + i];
            y[t * rows + o] = acc * __half2float(scales[o]);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s model.sx\n", argv[0]); return 1; }
    try {
        sx::File f = sx::load(argv[1]);
        sx::validate(f);
        sx::Views v = sx::map_views(f, true, false);

        const sx::Tensor* ln = find_tensor(f, "model.layers.0.input_layernorm.weight");
        const sx::Tensor* q  = find_tensor(f, "model.layers.0.self_attn.q_proj.weight");
        const sx::Tensor* k  = find_tensor(f, "model.layers.0.self_attn.k_proj.weight");
        const sx::Tensor* vv = find_tensor(f, "model.layers.0.self_attn.v_proj.weight");
        if (!ln || !q || !k || !vv) throw std::runtime_error("missing layer-0 tensors");

        const int hidden = 2048;
        const int tokens = 4;
        const int qrows = 2048, krows = 1024, vrows = 1024;

        std::vector<float> h(tokens * hidden);
        for (size_t i = 0; i < h.size(); ++i) h[i] = std::sin((float)i * 0.001f) * 0.5f;

        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* d_y = nullptr;
        float* d_ln = nullptr;
        hipMalloc(&d_x, h.size() * sizeof(float));
        hipMalloc(&d_norm, h.size() * sizeof(float));
        hipMalloc(&d_y, (size_t)tokens * (qrows + krows + vrows) * sizeof(float));
        hipMalloc(&d_ln, hidden * sizeof(float));
        hipMemcpy(d_x, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice);
        hipMemcpy(d_ln, v.weights + (ln->data_offset - f.header.weights_offset), hidden * sizeof(float), hipMemcpyHostToDevice);

        rmsnorm_kernel<<<tokens, 256>>>(d_x, d_ln, d_norm, tokens, hidden, 1e-6f);

        auto run = [&](const sx::Tensor* t, int rows, float* out) {
            const int8_t* w = reinterpret_cast<const int8_t*>(v.weights + (t->data_offset - f.header.weights_offset));
            const __half* s = reinterpret_cast<const __half*>(v.weights + (t->scale_offset - f.header.weights_offset));
            dim3 grid(rows, tokens);
            int8_matvec_kernel<<<grid, 256>>>(w, s, d_norm, out, rows, hidden, tokens);
        };
        run(q, qrows, d_y);
        run(k, krows, d_y + (size_t)tokens * qrows);
        run(vv, vrows, d_y + (size_t)tokens * (qrows + krows));
        hipDeviceSynchronize();

        std::vector<float> gpu((size_t)tokens * (qrows + krows + vrows));
        hipMemcpy(gpu.data(), d_y, gpu.size() * sizeof(float), hipMemcpyDeviceToHost);

        std::vector<float> norm(tokens * hidden);
        // CPU reference for RMSNorm.
        const float* lnw = reinterpret_cast<const float*>(v.weights + (ln->data_offset - f.header.weights_offset));
        for (int t = 0; t < tokens; ++t) {
            float ss = 0.0f;
            for (int i = 0; i < hidden; ++i) ss += h[t * hidden + i] * h[t * hidden + i];
            float inv = 1.0f / std::sqrt(ss / hidden + 1e-6f);
            for (int i = 0; i < hidden; ++i) norm[t * hidden + i] = h[t * hidden + i] * inv * lnw[i];
        }
        std::vector<float> ref((size_t)tokens * (qrows + krows + vrows));
        auto runref = [&](const sx::Tensor* t, int rows, float* out) {
            ref_matvec(reinterpret_cast<const int8_t*>(v.weights + (t->data_offset - f.header.weights_offset)),
                       reinterpret_cast<const __half*>(v.weights + (t->scale_offset - f.header.weights_offset)),
                       norm.data(), out, rows, hidden, tokens);
        };
        runref(q, qrows, ref.data());
        runref(k, krows, ref.data() + (size_t)tokens * qrows);
        runref(vv, vrows, ref.data() + (size_t)tokens * (qrows + krows));

        float max_abs = 0.0f;
        double sum_sq = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            float d = gpu[i] - ref[i];
            max_abs = std::fmax(max_abs, std::fabs(d));
            sum_sq += (double)d * d;
        }
        std::printf("layer0 QKV: tokens=%d q=%d k=%d v=%d\n", tokens, qrows, krows, vrows);
        std::printf("max_abs=%.6g  rmse=%.6g\n", max_abs, std::sqrt(sum_sq / ref.size()));
        std::printf("q[0]=%.6f ref=%.6f\n", gpu[0], ref[0]);
        std::printf("%s\n", max_abs < 2e-3f ? "PASS" : "FAIL");

        hipFree(d_x); hipFree(d_norm); hipFree(d_y); hipFree(d_ln);
        sx::unmap_views(v);
        return max_abs < 2e-3f ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sx-layer0: %s\n", e.what());
        return 2;
    }
}
