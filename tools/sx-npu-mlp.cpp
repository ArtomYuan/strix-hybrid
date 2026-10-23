#include "sx/format.h"
#include "sx/npu_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <model.sx> <xclbin> <insts.bin>\n", argv[0]);
        return 1;
    }

    constexpr int TOKENS = 512;
    constexpr int HIDDEN = 2048;
    constexpr int INTER = 6144;
    constexpr int TILE = 512;
    constexpr int REF_T = 8;
    constexpr float EPS = 1e-6f;

    try {
        sx::File f = sx::load(argv[1]);
        sx::validate(f);

        const sx::Tensor* pg = find_tensor(f, "model.layers.0.post_attention_layernorm.weight");
        const sx::Tensor* gw = find_tensor(f, "model.layers.0.mlp.gate_proj.weight");
        const sx::Tensor* uw = find_tensor(f, "model.layers.0.mlp.up_proj.weight");
        const sx::Tensor* dw = find_tensor(f, "model.layers.0.mlp.down_proj.weight");
        if (!pg || !gw || !uw || !dw) { std::printf("missing MLP tensor\n"); return 1; }
        const float* gamma = reinterpret_cast<const float*>(f.base + pg->data_offset);
        const int8_t* gq = reinterpret_cast<const int8_t*>(f.base + gw->data_offset);
        const int8_t* uq = reinterpret_cast<const int8_t*>(f.base + uw->data_offset);
        const int8_t* dq = reinterpret_cast<const int8_t*>(f.base + dw->data_offset);
        const uint16_t* gs = reinterpret_cast<const uint16_t*>(f.base + gw->scale_offset);
        const uint16_t* us = reinterpret_cast<const uint16_t*>(f.base + uw->scale_offset);
        const uint16_t* ds = reinterpret_cast<const uint16_t*>(f.base + dw->scale_offset);

        std::vector<float> x((size_t)TOKENS * HIDDEN), norm((size_t)TOKENS * HIDDEN);
        std::vector<float> a_scale(TOKENS);
        std::vector<int8_t> a_q((size_t)TOKENS * HIDDEN);
        for (int t = 0; t < TOKENS; ++t) {
            for (int i = 0; i < HIDDEN; ++i)
                x[(size_t)t * HIDDEN + i] =
                    std::sin((float)(i + t * 13) * 0.019f) * 0.6f +
                    std::cos((float)(i + t * 5) * 0.023f) * 0.25f;
            float ss = 0.0f;
            for (int i = 0; i < HIDDEN; ++i) { float v = x[(size_t)t * HIDDEN + i]; ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / HIDDEN + EPS);
            float amax = 0.0f;
            for (int i = 0; i < HIDDEN; ++i) {
                norm[(size_t)t * HIDDEN + i] = x[(size_t)t * HIDDEN + i] * inv * gamma[i];
                amax = std::max(amax, std::fabs(norm[(size_t)t * HIDDEN + i]));
            }
            a_scale[t] = amax / 127.0f;
            for (int i = 0; i < HIDDEN; ++i)
                a_q[(size_t)t * HIDDEN + i] = (int8_t)std::lround(norm[(size_t)t * HIDDEN + i] / a_scale[t]);
        }

        auto pack = [&](const int8_t* w, int out_dim, int in_dim) {
            const int nt = out_dim / TILE, kt = in_dim / TILE;
            std::vector<int8_t> packed((size_t)nt * kt * TILE * TILE);
            for (int n = 0; n < nt; ++n)
                for (int k = 0; k < kt; ++k) {
                    int8_t* dst = packed.data() + ((size_t)n * kt + k) * TILE * TILE;
                    for (int nn = 0; nn < TILE; ++nn)
                        for (int kk = 0; kk < TILE; ++kk)
                            dst[(size_t)kk * TILE + nn] = w[(size_t)(n * TILE + nn) * in_dim + k * TILE + kk];
                }
            return packed;
        };

        auto tiles_from = [&](const std::vector<int8_t>& q, int in_dim) {
            const int kt = in_dim / TILE;
            std::vector<std::vector<int8_t>> tiles(kt);
            for (int k = 0; k < kt; ++k) {
                tiles[k].assign((size_t)TILE * TILE, 0);
                for (int t = 0; t < TOKENS; ++t)
                    for (int kk = 0; kk < TILE; ++kk)
                        tiles[k][(size_t)t * TILE + kk] = q[(size_t)t * in_dim + k * TILE + kk];
            }
            return tiles;
        };

        auto t_pack0 = std::chrono::steady_clock::now();
        auto gate_b = pack(gq, INTER, HIDDEN);
        auto up_b = pack(uq, INTER, HIDDEN);
        auto down_b = pack(dq, HIDDEN, INTER);
        auto n_tiles = tiles_from(a_q, HIDDEN);
        auto t_pack1 = std::chrono::steady_clock::now();

        sx::NpuXrtBackend backend;
        std::string error;
        if (!backend.open(argv[2], argv[3], &error)) { std::printf("open: %s\n", error.c_str()); return 1; }

        std::vector<int32_t> C((size_t)TILE * TILE);
        std::vector<int32_t> acc((size_t)TOKENS * TILE);
        double npu_ms = 0.0;
        auto run_packed = [&](const std::vector<int8_t>& b, int out_dim, int in_dim,
                              const std::vector<std::vector<int8_t>>& at,
                              const std::vector<float>& s_act,
                              const uint16_t* s_w,
                              std::vector<float>& out) {
            const int nt = out_dim / TILE, kt = in_dim / TILE;
            out.assign((size_t)TOKENS * out_dim, 0.0f);
            for (int n = 0; n < nt; ++n) {
                std::fill(acc.begin(), acc.end(), 0);
                for (int k = 0; k < kt; ++k) {
                    const int8_t* bb = b.data() + ((size_t)n * kt + k) * TILE * TILE;
                    auto t0 = std::chrono::steady_clock::now();
                    bool ok = backend.run(TILE, TILE, TILE, at[k].data(), bb, C.data(), &error);
                    auto t1 = std::chrono::steady_clock::now();
                    npu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (!ok) throw std::runtime_error("npu run: " + error);
                    for (int t = 0; t < TOKENS; ++t)
                        for (int nn = 0; nn < TILE; ++nn)
                            acc[(size_t)t * TILE + nn] += C[(size_t)t * TILE + nn];
                }
                for (int t = 0; t < TOKENS; ++t)
                    for (int nn = 0; nn < TILE; ++nn) {
                        int o = n * TILE + nn;
                        out[(size_t)t * out_dim + o] =
                            (float)acc[(size_t)t * TILE + nn] * s_act[t] * half_to_float(s_w[o]);
                    }
            }
        };

        std::vector<float> gate_a, up_a;
        run_packed(gate_b, INTER, HIDDEN, n_tiles, a_scale, gs, gate_a);
        run_packed(up_b, INTER, HIDDEN, n_tiles, a_scale, us, up_a);
        for (int t = 0; t < TOKENS; ++t) {
            for (int o = 0; o < INTER; ++o) {
                float v = gate_a[(size_t)t * INTER + o];
                v = v / (1.0f + std::exp(-v)) * up_a[(size_t)t * INTER + o];
                gate_a[(size_t)t * INTER + o] = v;
            }
        }

        std::vector<float> d_scale(TOKENS);
        std::vector<int8_t> act_q((size_t)TOKENS * INTER);
        for (int t = 0; t < TOKENS; ++t) {
            float amax = 0.0f;
            for (int o = 0; o < INTER; ++o) amax = std::max(amax, std::fabs(gate_a[(size_t)t * INTER + o]));
            d_scale[t] = amax / 127.0f;
            for (int o = 0; o < INTER; ++o)
                act_q[(size_t)t * INTER + o] = (int8_t)std::lround(gate_a[(size_t)t * INTER + o] / d_scale[t]);
        }
        auto act_tiles = tiles_from(act_q, INTER);
        std::vector<float> down_a;
        run_packed(down_b, HIDDEN, INTER, act_tiles, d_scale, ds, down_a);

        double max_abs = 0.0, mean_abs = 0.0;
        for (int t = 0; t < REF_T; ++t) {
            std::vector<double> gref(INTER, 0.0), uref(INTER, 0.0), dref(HIDDEN, 0.0);
            for (int o = 0; o < INTER; ++o) {
                for (int i = 0; i < HIDDEN; ++i) {
                    gref[o] += (double)norm[(size_t)t * HIDDEN + i] *
                               (double)gq[(size_t)o * HIDDEN + i] * (double)half_to_float(gs[o]);
                    uref[o] += (double)norm[(size_t)t * HIDDEN + i] *
                               (double)uq[(size_t)o * HIDDEN + i] * (double)half_to_float(us[o]);
                }
            }
            std::vector<double> act(INTER);
            for (int o = 0; o < INTER; ++o) {
                double g = gref[o];
                act[o] = (g / (1.0 + std::exp(-g))) * uref[o];
            }
            for (int o = 0; o < HIDDEN; ++o) {
                for (int k = 0; k < INTER; ++k)
                    dref[o] += act[k] * (double)dq[(size_t)o * INTER + k] * (double)half_to_float(ds[o]);
            }
            for (int o = 0; o < HIDDEN; ++o) {
                double d = std::fabs((double)down_a[(size_t)t * HIDDEN + o] - dref[o]);
                max_abs = std::max(max_abs, d);
                mean_abs += d;
            }
        }
        mean_abs /= (double)REF_T * HIDDEN;
        std::printf("mlp tokens=%d max_abs=%.6g mean_abs=%.6g ref_tokens=%d\n", TOKENS, max_abs, mean_abs, REF_T);
        double pack_ms = std::chrono::duration<double, std::milli>(t_pack1 - t_pack0).count();
        std::printf("pack_ms=%.3f npu_ms=%.3f gemm_calls=144\n", pack_ms, npu_ms);
        return 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
