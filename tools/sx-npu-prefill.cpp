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
    std::string name;
    int out_dim;
    const int8_t* wq;
    const uint16_t* ws;
    std::vector<int8_t> packed_b;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <model.sx> <xclbin> <insts.bin>\n", argv[0]);
        return 1;
    }

    constexpr int TOKENS = 512;
    constexpr int HIDDEN = 2048;
    constexpr int TILE = 512;
    constexpr float EPS = 1e-6f;
    constexpr int KT = HIDDEN / TILE;

    try {
        sx::File f = sx::load(argv[1]);
        sx::validate(f);

        const sx::Tensor* gamma_t = find_tensor(f, "model.layers.0.input_layernorm.weight");
        if (!gamma_t) { std::printf("missing layernorm\n"); return 1; }
        const float* gamma = reinterpret_cast<const float*>(f.base + gamma_t->data_offset);

        std::vector<float> x((size_t)TOKENS * HIDDEN), norm((size_t)TOKENS * HIDDEN);
        for (int t = 0; t < TOKENS; ++t)
            for (int i = 0; i < HIDDEN; ++i)
                x[(size_t)t * HIDDEN + i] =
                    std::sin((float)(i + t * 7) * 0.017f) * 0.7f +
                    std::cos((float)(i + t * 11) * 0.031f) * 0.2f;

        std::vector<float> a_scale(TOKENS);
        std::vector<int8_t> a_q((size_t)TOKENS * HIDDEN);
        for (int t = 0; t < TOKENS; ++t) {
            float ss = 0.0f;
            for (int i = 0; i < HIDDEN; ++i) {
                float v = x[(size_t)t * HIDDEN + i];
                ss += v * v;
            }
            float inv = 1.0f / std::sqrt(ss / HIDDEN + EPS);
            float amax = 0.0f;
            for (int i = 0; i < HIDDEN; ++i) {
                float v = x[(size_t)t * HIDDEN + i] * inv * gamma[i];
                norm[(size_t)t * HIDDEN + i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            a_scale[t] = amax / 127.0f;
            for (int i = 0; i < HIDDEN; ++i)
                a_q[(size_t)t * HIDDEN + i] =
                    (int8_t)std::lround(norm[(size_t)t * HIDDEN + i] / a_scale[t]);
        }

        Projection projections[] = {
            {"model.layers.0.self_attn.q_proj.weight", 2048, nullptr, nullptr, {}},
            {"model.layers.0.self_attn.k_proj.weight", 1024, nullptr, nullptr, {}},
            {"model.layers.0.self_attn.v_proj.weight", 1024, nullptr, nullptr, {}},
        };

        auto t_pack0 = std::chrono::steady_clock::now();

        std::vector<std::vector<int8_t>> a_tiles(KT);
        for (int kt = 0; kt < KT; ++kt) {
            a_tiles[kt].assign((size_t)TILE * TILE, 0);
            for (int t = 0; t < TOKENS; ++t)
                for (int k = 0; k < TILE; ++k)
                    a_tiles[kt][(size_t)t * TILE + k] = a_q[(size_t)t * HIDDEN + kt * TILE + k];
        }

        for (auto& p : projections) {
            const sx::Tensor* w = find_tensor(f, p.name);
            if (!w || w->rank != 2 || w->dtype != (uint32_t)sx::DType::Int8) {
                std::printf("missing weight %s\n", p.name.c_str());
                return 1;
            }
            const int out_dim = (int)w->dims[0];
            const int in_dim = (int)w->dims[1];
            if (out_dim != p.out_dim || in_dim != HIDDEN || w->scale_count != (uint32_t)out_dim) {
                std::printf("bad shape %s: %dx%d scales=%u\n", p.name.c_str(), out_dim, in_dim, w->scale_count);
                return 1;
            }
            p.wq = reinterpret_cast<const int8_t*>(f.base + w->data_offset);
            p.ws = reinterpret_cast<const uint16_t*>(f.base + w->scale_offset);

            const int nt_count = out_dim / TILE;
            p.packed_b.resize((size_t)nt_count * KT * TILE * TILE);
            for (int nt = 0; nt < nt_count; ++nt)
                for (int kt = 0; kt < KT; ++kt) {
                    int8_t* dst = p.packed_b.data() + ((size_t)nt * KT + kt) * TILE * TILE;
                    for (int n = 0; n < TILE; ++n)
                        for (int k = 0; k < TILE; ++k)
                            dst[(size_t)k * TILE + n] =
                                p.wq[(size_t)(nt * TILE + n) * HIDDEN + kt * TILE + k];
                }
        }
        auto t_pack1 = std::chrono::steady_clock::now();

        sx::NpuXrtBackend backend;
        std::string error;
        if (!backend.open(argv[2], argv[3], &error)) {
            std::printf("npu open failed: %s\n", error.c_str());
            return 1;
        }

        std::vector<int32_t> C((size_t)TILE * TILE);
        std::vector<int32_t> acc((size_t)TOKENS * TILE);
        std::vector<float> actual;

        double npu_call_ms = 0.0;
        for (auto& p : projections) {
            const int nt_count = p.out_dim / TILE;
            actual.assign((size_t)TOKENS * p.out_dim, 0.0f);
            for (int nt = 0; nt < nt_count; ++nt) {
                std::fill(acc.begin(), acc.end(), 0);
                for (int kt = 0; kt < KT; ++kt) {
                    const int8_t* b = p.packed_b.data() + ((size_t)nt * KT + kt) * TILE * TILE;
                    auto t_call0 = std::chrono::steady_clock::now();
                    bool ok = backend.run(TILE, TILE, TILE, a_tiles[kt].data(), b, C.data(), &error);
                    auto t_call1 = std::chrono::steady_clock::now();
                    npu_call_ms += std::chrono::duration<double, std::milli>(t_call1 - t_call0).count();
                    if (!ok) {
                        std::printf("npu run failed: %s\n", error.c_str());
                        return 1;
                    }
                    for (int t = 0; t < TOKENS; ++t)
                        for (int n = 0; n < TILE; ++n)
                            acc[(size_t)t * TILE + n] += C[(size_t)t * TILE + n];
                }
                for (int t = 0; t < TOKENS; ++t)
                    for (int n = 0; n < TILE; ++n) {
                        int o = nt * TILE + n;
                        actual[(size_t)t * p.out_dim + o] =
                            (float)acc[(size_t)t * TILE + n] * a_scale[t] * half_to_float(p.ws[o]);
                    }
            }

            double max_abs = 0.0, mean_abs = 0.0;
            for (int t = 0; t < TOKENS; ++t) {
                for (int o = 0; o < p.out_dim; ++o) {
                    double s = 0.0;
                    for (int k = 0; k < HIDDEN; ++k)
                        s += (double)norm[(size_t)t * HIDDEN + k] *
                             (double)p.wq[(size_t)o * HIDDEN + k] *
                             (double)half_to_float(p.ws[o]);
                    double d = std::fabs((double)actual[(size_t)t * p.out_dim + o] - s);
                    max_abs = std::max(max_abs, d);
                    mean_abs += d;
                }
            }
            mean_abs /= (double)TOKENS * p.out_dim;
            std::printf("%-12s out=%d tokens=%d max_abs=%.6g mean_abs=%.6g\n",
                        p.name.c_str(), p.out_dim, TOKENS, max_abs, mean_abs);
        }
        double pack_ms = std::chrono::duration<double, std::milli>(t_pack1 - t_pack0).count();
        std::printf("pack_ms=%.3f npu_ms=%.3f tokens=%d tok_per_s=%.1f gemm_calls=32\n",
                    pack_ms, npu_call_ms, TOKENS, TOKENS * 1000.0 / npu_call_ms);
        return 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
