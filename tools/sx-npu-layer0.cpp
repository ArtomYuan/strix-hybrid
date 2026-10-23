#include "sx/format.h"
#include "sx/npu_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const sx::Tensor* find_tensor(const sx::File& f, const std::string& name) {
    for (const auto& t : f.tensors) if (name == t.name) return &t;
    return nullptr;
}

float half_to_float(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, sizeof(v));
    return (float)v;
}

struct Projection {
    const char* name;
    int out_dim;
};

struct Result {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double mean_abs = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <model.sx> <xclbin> <insts.bin>\n", argv[0]);
        return 1;
    }

    constexpr int HIDDEN = 2048;
    constexpr int TILE = 512;
    constexpr float EPS = 1e-6f;

    try {
        sx::File f = sx::load(argv[1]);
        sx::validate(f);

        const sx::Tensor* gamma_t = find_tensor(f, "model.layers.0.input_layernorm.weight");
        if (!gamma_t) { std::printf("missing layernorm\n"); return 1; }
        const float* gamma = reinterpret_cast<const float*>(f.base + gamma_t->data_offset);

        std::vector<float> x(HIDDEN), norm(HIDDEN);
        for (int i = 0; i < HIDDEN; ++i)
            x[i] = std::sin((float)i * 0.017f) * 0.7f + std::cos((float)i * 0.031f) * 0.2f;

        float ss = 0.0f;
        for (float v : x) ss += v * v;
        float inv = 1.0f / std::sqrt(ss / HIDDEN + EPS);
        for (int i = 0; i < HIDDEN; ++i) norm[i] = x[i] * inv * gamma[i];

        float amax = 0.0f;
        for (float v : norm) amax = std::max(amax, std::fabs(v));
        float a_scale = amax / 127.0f;
        std::vector<int8_t> a_q(HIDDEN);
        for (int i = 0; i < HIDDEN; ++i)
            a_q[i] = (int8_t)std::lround(norm[i] / a_scale);

        sx::NpuXrtBackend backend;
        std::string error;
        if (!backend.open(argv[2], argv[3], &error)) {
            std::printf("npu open failed: %s\n", error.c_str());
            return 1;
        }

        const Projection projections[] = {
            {"model.layers.0.self_attn.q_proj.weight", 2048},
            {"model.layers.0.self_attn.k_proj.weight", 1024},
            {"model.layers.0.self_attn.v_proj.weight", 1024},
        };

        std::vector<float> A(TILE * TILE, 0.0f);
        std::vector<int8_t> A8(TILE * TILE, 0);
        std::vector<int8_t> B8(TILE * TILE);
        std::vector<int32_t> C(TILE * TILE);

        auto t_start = std::chrono::steady_clock::now();
        for (const auto& p : projections) {
            const sx::Tensor* w = find_tensor(f, p.name);
            if (!w || w->rank != 2 || w->dtype != (uint32_t)sx::DType::Int8) {
                std::printf("missing weight %s\n", p.name);
                return 1;
            }
            const int out_dim = (int)w->dims[0];
            const int in_dim = (int)w->dims[1];
            if (out_dim != p.out_dim || in_dim != HIDDEN || w->scale_count != (uint32_t)out_dim) {
                std::printf("bad shape %s: %dx%d scales=%u\n", p.name, out_dim, in_dim, w->scale_count);
                return 1;
            }
            const int8_t* wq = reinterpret_cast<const int8_t*>(f.base + w->data_offset);
            const uint16_t* ws = reinterpret_cast<const uint16_t*>(f.base + w->scale_offset);

            std::vector<float> actual(out_dim, 0.0f);
            std::vector<float> ref(out_dim, 0.0f);

            for (int nt = 0; nt < out_dim / TILE; ++nt) {
                std::vector<int32_t> acc(TILE, 0);
                for (int kt = 0; kt < HIDDEN / TILE; ++kt) {
                    std::fill(A8.begin(), A8.end(), 0);
                    for (int k = 0; k < TILE; ++k)
                        A8[0 * TILE + k] = a_q[kt * TILE + k];

                    for (int n = 0; n < TILE; ++n)
                        for (int k = 0; k < TILE; ++k)
                            B8[k * TILE + n] = wq[(nt * TILE + n) * HIDDEN + (kt * TILE + k)];

                    if (!backend.run(TILE, TILE, TILE, A8.data(), B8.data(), C.data(), &error)) {
                        std::printf("npu run failed: %s\n", error.c_str());
                        return 1;
                    }
                    for (int n = 0; n < TILE; ++n) acc[n] += C[n];
                }
                for (int n = 0; n < TILE; ++n) {
                    int o = nt * TILE + n;
                    actual[o] = (float)acc[n] * a_scale * half_to_float(ws[o]);
                }
            }

            for (int o = 0; o < out_dim; ++o) {
                double s = 0.0;
                for (int k = 0; k < HIDDEN; ++k)
                    s += (double)norm[k] * (double)wq[o * HIDDEN + k] * (double)half_to_float(ws[o]);
                ref[o] = (float)s;
            }

            Result r;
            for (int o = 0; o < out_dim; ++o) {
                double d = std::fabs((double)actual[o] - ref[o]);
                r.max_abs = std::max(r.max_abs, d);
                r.mean_abs += d;
                double denom = std::max(1e-6, std::fabs((double)ref[o]));
                r.max_rel = std::max(r.max_rel, d / denom);
            }
            r.mean_abs /= out_dim;
            std::printf("%-12s out=%d max_abs=%.6g mean_abs=%.6g max_rel=%.6g\n",
                        p.name, out_dim, r.max_abs, r.mean_abs, r.max_rel);
        }
        auto t_end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::printf("npu_qkv_total_ms=%.3f gemm_calls=32\n", ms);
        return 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
