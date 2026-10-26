#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void attn_kernel(const float* __restrict__ q,
                            const float* __restrict__ k,
                            const float* __restrict__ v,
                            float* __restrict__ out,
                            int tokens, int qh, int kvh, int hd) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int kh = h / (qh / kvh);
    const int tid = threadIdx.x;
    extern __shared__ float s[];          // scores[tokens]
    __shared__ float red[256];

    const float* qp = q + ((size_t)t * qh + h) * hd;
    const float scale = 1.0f / sqrtf((float)hd);

    float lmax = -1e30f;
    for (int key = tid; key <= t; key += blockDim.x) {
        const float* kp = k + ((size_t)key * kvh + kh) * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
        s[key] = dot * scale;
        lmax = fmaxf(lmax, s[key]);
    }
    red[tid] = lmax;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int key = tid; key <= t; key += blockDim.x) {
        s[key] = expf(s[key] - m);
        lsum += s[key];
    }
    red[tid] = lsum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();

    if (tid < hd) {
        float acc = 0.0f;
        for (int key = 0; key <= t; ++key) {
            acc += s[key] * v[((size_t)key * kvh + kh) * hd + tid];
        }
        out[((size_t)t * qh + h) * hd + tid] = acc * inv;
    }
}

extern "C" int attention_gpu(const float* q, const float* k, const float* v,
                             float* out, int tokens, int qh, int kvh, int hd) {
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    const size_t nq = (size_t)tokens * qh * hd;
    const size_t nk = (size_t)tokens * kvh * hd;
    if (hipMalloc(&dq, nq * sizeof(float)) != hipSuccess) return 1;
    if (hipMalloc(&dk, nk * sizeof(float)) != hipSuccess) return 2;
    if (hipMalloc(&dv, nk * sizeof(float)) != hipSuccess) return 3;
    if (hipMalloc(&dout, nq * sizeof(float)) != hipSuccess) return 4;
    hipMemcpy(dq, q, nq * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dk, k, nk * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dv, v, nk * sizeof(float), hipMemcpyHostToDevice);
    dim3 grid(qh, tokens);
    attn_kernel<<<grid, 128, tokens * sizeof(float)>>>(dq, dk, dv, dout, tokens, qh, kvh, hd);
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) { std::printf("attention_gpu: %s\n", hipGetErrorString(err)); return 5; }
    hipMemcpy(out, dout, nq * sizeof(float), hipMemcpyDeviceToHost);
    hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout);
    return 0;
}
