#include "sx/format.h"
#include "sx/npu_backend.h"
#include "sx/kv_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int attention_gpu(const float*, const float*, const float*, float*, int, int, int, int);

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

void rmsnorm(const std::vector<float>& x, const float* gamma, std::vector<float>& out,
             int tokens, int cols, float eps) {
    out.assign((size_t)tokens * cols, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        float ss = 0.0f;
        for (int i = 0; i < cols; ++i) { float v = x[(size_t)t * cols + i]; ss += v * v; }
        float inv = 1.0f / std::sqrt(ss / cols + eps);
        for (int i = 0; i < cols; ++i)
            out[(size_t)t * cols + i] = x[(size_t)t * cols + i] * inv * gamma[i];
    }
}

void quantize(const std::vector<float>& x, int tokens, int cols,
              std::vector<float>& scale, std::vector<int8_t>& q) {
    scale.assign(tokens, 0.0f);
    q.assign((size_t)tokens * cols, 0);
    for (int t = 0; t < tokens; ++t) {
        float amax = 0.0f;
        for (int i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(x[(size_t)t * cols + i]));
        scale[t] = amax / 127.0f;
        for (int i = 0; i < cols; ++i)
            q[(size_t)t * cols + i] = (int8_t)std::lround(x[(size_t)t * cols + i] / scale[t]);
    }
}

std::vector<int8_t> pack_weight(const int8_t* w, int out_dim, int in_dim, int tile) {
    const int nt = out_dim / tile, kt = in_dim / tile;
    std::vector<int8_t> packed((size_t)nt * kt * tile * tile);
    for (int n = 0; n < nt; ++n)
        for (int k = 0; k < kt; ++k) {
            int8_t* dst = packed.data() + ((size_t)n * kt + k) * tile * tile;
            for (int nn = 0; nn < tile; ++nn)
                for (int kk = 0; kk < tile; ++kk)
                    dst[(size_t)kk * tile + nn] =
                        w[(size_t)(n * tile + nn) * in_dim + k * tile + kk];
        }
    return packed;
}

std::vector<int8_t> pack_weight_wa(const int8_t* w, int out_dim, int in_dim) {
    // w is [out][in]; whole_array B is [in][out], row-major.
    std::vector<int8_t> b((size_t)in_dim * out_dim);
    for (int n = 0; n < out_dim; ++n)
        for (int k = 0; k < in_dim; ++k)
            b[(size_t)k * out_dim + n] = w[(size_t)n * in_dim + k];
    return b;
}

std::vector<int8_t> pack_cached_wa(const int8_t* w, int out_dim, int in_dim,
                                    const std::string& tag, const std::string& cache_dir) {
    const size_t n = (size_t)out_dim * in_dim;
    if (!cache_dir.empty()) {
        std::FILE* f = std::fopen((cache_dir + "/" + tag + ".bin").c_str(), "rb");
        if (f) { std::vector<int8_t> out(n); bool ok = std::fread(out.data(),1,n,f)==n; std::fclose(f); if (ok) return out; }
    }
    auto out = pack_weight_wa(w, out_dim, in_dim);
    if (!cache_dir.empty()) { std::FILE* f = std::fopen((cache_dir + "/" + tag + ".bin").c_str(),"wb"); if(f){std::fwrite(out.data(),1,n,f);std::fclose(f);} }
    return out;
}

std::vector<std::vector<int8_t>> activation_tiles(const std::vector<int8_t>& q, int tokens,
                                                    int cols, int tile) {
    const int kt = cols / tile;
    std::vector<std::vector<int8_t>> tiles(kt);
    for (int k = 0; k < kt; ++k) {
        tiles[k].assign((size_t)tile * tile, 0);
        for (int t = 0; t < tokens; ++t)
            for (int kk = 0; kk < tile; ++kk)
                tiles[k][(size_t)t * tile + kk] = q[(size_t)t * cols + k * tile + kk];
    }
    return tiles;
}


std::vector<int8_t> pack_cached(const int8_t* w, int out_dim, int in_dim, int tile,
                                const std::string& tag, const std::string& cache_dir) {
    const size_t n = (size_t)out_dim * in_dim;
    if (!cache_dir.empty()) {
        const std::string path = cache_dir + "/" + tag + ".bin";
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f) {
            std::vector<int8_t> out(n);
            bool ok = std::fread(out.data(), 1, n, f) == n;
            std::fclose(f);
            if (ok) return out;
        }
    }
    auto out = pack_weight(w, out_dim, in_dim, tile);
    if (!cache_dir.empty()) {
        std::FILE* f = std::fopen((cache_dir + "/" + tag + ".bin").c_str(), "wb");
        if (f) { std::fwrite(out.data(), 1, n, f); std::fclose(f); }
    }
    return out;
}

void run_gemm(sx::NpuXrtBackend& backend,
              const std::vector<std::vector<int8_t>>& at,
              const std::vector<int8_t>& b,
              int out_dim, int in_dim,
              const std::vector<float>& s_act,
              const uint16_t* s_w,
              std::vector<float>& out,
              double& npu_ms,
              const int tile = 512) {
    const int nt = out_dim / tile, kt = in_dim / tile;
    std::vector<int32_t> C((size_t)tile * tile);
    std::vector<int32_t> acc((size_t)at[0].size() / tile * tile, 0);
    const int tokens = (int)(at[0].size() / tile);
    out.assign((size_t)tokens * out_dim, 0.0f);
    std::string error;
    for (int n = 0; n < nt; ++n) {
        std::fill(acc.begin(), acc.end(), 0);
        for (int k = 0; k < kt; ++k) {
            const int8_t* bb = b.data() + ((size_t)n * kt + k) * tile * tile;
            auto t0 = std::chrono::steady_clock::now();
            bool ok = backend.run(tile, tile, tile, at[k].data(), bb, C.data(), &error);
            auto t1 = std::chrono::steady_clock::now();
            npu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (!ok) throw std::runtime_error("npu run: " + error);
            for (int t = 0; t < tokens; ++t)
                for (int nn = 0; nn < tile; ++nn)
                    acc[(size_t)t * tile + nn] += C[(size_t)t * tile + nn];
        }
        for (int t = 0; t < tokens; ++t)
            for (int nn = 0; nn < tile; ++nn) {
                int o = n * tile + nn;
                out[(size_t)t * out_dim + o] =
                    (float)acc[(size_t)t * tile + nn] * s_act[t] * half_to_float(s_w[o]);
            }
    }
}

void rope(std::vector<float>& x, int tokens, int heads, int head_dim, float theta) {
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < heads; ++h) {
            float* base = x.data() + ((size_t)t * heads + h) * head_dim;
            for (int i = 0; i < head_dim / 2; ++i) {
                float freq = 1.0f / std::pow(theta, (2.0f * i) / head_dim);
                float angle = (float)t * freq;
                float c = std::cos(angle), s = std::sin(angle);
                float x0 = base[i], x1 = base[i + head_dim / 2];
                base[i] = x0 * c - x1 * s;
                base[i + head_dim / 2] = x0 * s + x1 * c;
            }
        }
}

void qk_norm(std::vector<float>& x, int tokens, int heads, int hd,
             const float* w, float eps) {
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < heads; ++h) {
            float* base = x.data() + ((size_t)t * heads + h) * hd;
            float ss = 0.0f;
            for (int d = 0; d < hd; ++d) ss += base[d] * base[d];
            float inv = 1.0f / std::sqrt(ss / hd + eps);
            for (int d = 0; d < hd; ++d) base[d] = base[d] * inv * w[d];
        }
}

std::vector<float> attention(const std::vector<float>& q, const std::vector<float>& k,
                             const std::vector<float>& v, int tokens, int qh, int kvh, int hd) {
    std::vector<float> out((size_t)tokens * qh * hd, 0.0f);
    std::vector<float> scores(tokens);
    const float scale = 1.0f / std::sqrt((float)hd);
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < qh; ++h) {
            int kh = h / (qh / kvh);
            const float* qp = q.data() + ((size_t)t * qh + h) * hd;
            float maxv = -1e30f;
            for (int s = 0; s <= t; ++s) {
                const float* kp = k.data() + ((size_t)s * kvh + kh) * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                scores[s] = dot * scale;
                maxv = std::max(maxv, scores[s]);
            }
            float sum = 0.0f;
            for (int s = 0; s <= t; ++s) { scores[s] = std::exp(scores[s] - maxv); sum += scores[s]; }
            float* op = out.data() + ((size_t)t * qh + h) * hd;
            for (int s = 0; s <= t; ++s) {
                float p = scores[s] / sum;
                const float* vp = v.data() + ((size_t)s * kvh + kh) * hd;
                for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
            }
        }
    return out;
}

void report(const char* name, const std::vector<float>& a, const std::vector<float>& r,
            int dim, int ref_t) {
    double max_abs = 0.0, mean_abs = 0.0;
    for (int t = 0; t < ref_t; ++t)
        for (int o = 0; o < dim; ++o) {
            double d = std::fabs((double)a[(size_t)t * dim + o] - (double)r[(size_t)t * dim + o]);
            max_abs = std::max(max_abs, d);
            mean_abs += d;
        }
    mean_abs /= (double)ref_t * dim;
    std::printf("  %-10s max_abs=%.6g mean_abs=%.6g\n", name, max_abs, mean_abs);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <model.sx> <xclbin> <insts.bin>\n", argv[0]);
        return 1;
    }

    if (argc < 6) {
        std::printf("usage: %s <model.sx> <xclbin> <insts.bin> <layer> <input.bin>\n", argv[0]);
        return 1;
    }
    const bool all = std::getenv("SX_ALL") != nullptr;
    const int layer_begin = all ? 0 : std::atoi(argv[4]);
    const int layer_end = all ? 28 : layer_begin + 1;
    const char* cache_env = std::getenv("SX_PACK_CACHE");
    const std::string cache_dir = cache_env ? cache_env : "";
    const std::string cache_tag = std::to_string(std::hash<std::string>{}(argv[1]) % 1000000);
    sx::File f;
    auto backend = std::make_unique<sx::NpuXrtBackend>();
    std::string error;
    try {
        f = sx::load(argv[1]);
        sx::validate(f);
        if (!backend->open(argv[2], argv[3], &error)) {
            std::printf("npu open failed: %s\n", error.c_str());
            return 1;
        }
    for (int layer = layer_begin; layer < layer_end; ++layer) {
    std::string input_path = argv[5];
    if (all && layer > 0) input_path = "/tmp/layer" + std::to_string(layer - 1) + "_out.bin";
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";

    constexpr int TOKENS = 512;
    constexpr int HIDDEN = 2048;
    constexpr int INTER = 6144;
    constexpr int TILE = 512;
    constexpr int REF_T = 0;
    constexpr int LIMBS = 3;
    constexpr int QKV_LIMBS = 3;
    constexpr float EPS = 1e-6f;

        auto tensor = [&](const std::string& name) {
            const sx::Tensor* t = find_tensor(f, name);
            if (!t) throw std::runtime_error(std::string("missing ") + name);
            return t;
        };

        const sx::Tensor* gamma1 = tensor(prefix + "input_layernorm.weight");
        const sx::Tensor* gamma2 = tensor(prefix + "post_attention_layernorm.weight");
        const sx::Tensor* qw = tensor(prefix + "self_attn.q_proj.weight");
        const sx::Tensor* kw = tensor(prefix + "self_attn.k_proj.weight");
        const sx::Tensor* vw = tensor(prefix + "self_attn.v_proj.weight");
        const sx::Tensor* ow = tensor(prefix + "self_attn.o_proj.weight");
        const sx::Tensor* qn = tensor(prefix + "self_attn.q_norm.weight");
        const sx::Tensor* kn = tensor(prefix + "self_attn.k_norm.weight");
        const sx::Tensor* gw = tensor(prefix + "mlp.gate_proj.weight");
        const sx::Tensor* uw = tensor(prefix + "mlp.up_proj.weight");
        const sx::Tensor* dw = tensor(prefix + "mlp.down_proj.weight");

        const float* g1 = reinterpret_cast<const float*>(f.base + gamma1->data_offset);
        const float* g2 = reinterpret_cast<const float*>(f.base + gamma2->data_offset);
        const float* qnw = reinterpret_cast<const float*>(f.base + qn->data_offset);
        const float* knw = reinterpret_cast<const float*>(f.base + kn->data_offset);
        const int8_t* qq = reinterpret_cast<const int8_t*>(f.base + qw->data_offset);
        const int8_t* kq = reinterpret_cast<const int8_t*>(f.base + kw->data_offset);
        const int8_t* vq = reinterpret_cast<const int8_t*>(f.base + vw->data_offset);
        const int8_t* oq = reinterpret_cast<const int8_t*>(f.base + ow->data_offset);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(f.base + qw->scale_offset);
        const uint16_t* ks = reinterpret_cast<const uint16_t*>(f.base + kw->scale_offset);
        const uint16_t* vs = reinterpret_cast<const uint16_t*>(f.base + vw->scale_offset);
        const uint16_t* os = reinterpret_cast<const uint16_t*>(f.base + ow->scale_offset);

        std::vector<float> x((size_t)TOKENS * HIDDEN);
        FILE* fi = std::fopen(input_path.c_str(), "rb");
        if (!fi) { std::printf("missing input_path\n"); return 1; }
        if (std::fread(x.data(), sizeof(float), x.size(), fi) != x.size()) { std::printf("short layer0 out\n"); return 1; }
        std::fclose(fi);

        std::vector<float> xref_file((size_t)REF_T * HIDDEN);
        FILE* fr = std::fopen(input_path.c_str(), "rb");
        if (!fr) { std::printf("missing input_path\n"); return 1; }
        if (std::fread(xref_file.data(), sizeof(float), xref_file.size(), fr) != xref_file.size()) { std::printf("short layer0 out\n"); return 1; }
        std::fclose(fr);

        double npu_ms = 0.0, pack_ms = 0.0, host_ms = 0.0, norm_ms = 0.0, attn_ms = 0.0;
        auto t_pack0 = std::chrono::steady_clock::now();
        auto qB = pack_cached(qq, 2048, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_q", cache_dir);
        auto kB = pack_cached(kq, 1024, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_k", cache_dir);
        auto vB = pack_cached(vq, 1024, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_v", cache_dir);
        auto oB = pack_cached(oq, 2048, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_o", cache_dir);
        auto gB = pack_cached(reinterpret_cast<const int8_t*>(f.base + gw->data_offset), INTER, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_g", cache_dir);
        auto uB = pack_cached(reinterpret_cast<const int8_t*>(f.base + uw->data_offset), INTER, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_u", cache_dir);
        auto dB = pack_cached(reinterpret_cast<const int8_t*>(f.base + dw->data_offset), HIDDEN, INTER, TILE, cache_tag + "_" + std::to_string(layer) + "_d", cache_dir);
        auto t_pack1 = std::chrono::steady_clock::now();
        pack_ms += std::chrono::duration<double, std::milli>(t_pack1 - t_pack0).count();

        std::vector<int32_t> C((size_t)TILE * TILE);
        std::vector<int32_t> acc_t((size_t)TOKENS * TILE);
        auto run_tiled = [&](const std::vector<int8_t>& b, int out_dim,
                             const std::vector<std::vector<int8_t>>& at,
                             int kt_count,
                             const std::vector<float>& scale,
                             const uint16_t* ws2,
                             std::vector<float>& out) {
            const int nt = out_dim / TILE;
            out.assign((size_t)TOKENS * out_dim, 0.0f);
            for (int n = 0; n < nt; ++n) {
                std::fill(acc_t.begin(), acc_t.end(), 0);
                auto h0 = std::chrono::steady_clock::now();
                for (int kt = 0; kt < kt_count; ++kt) {
                    const int8_t* bb = b.data() + ((size_t)n * kt_count + kt) * TILE * TILE;
                    auto t0 = std::chrono::steady_clock::now();
                    bool ok = backend->run(TILE, TILE, TILE, at[kt].data(), bb, C.data(), &error);
                    auto t1 = std::chrono::steady_clock::now();
                    npu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (!ok) throw std::runtime_error("npu tiled: " + error);
                    for (int t = 0; t < TOKENS; ++t)
                        for (int nn = 0; nn < TILE; ++nn)
                            acc_t[(size_t)t * TILE + nn] +=
                                (int32_t)std::lround((double)C[(size_t)t * TILE + nn] *
                                                     scale[(size_t)t * kt_count + kt]);
                }
                for (int t = 0; t < TOKENS; ++t)
                    for (int nn = 0; nn < TILE; ++nn)
                        out[(size_t)t * out_dim + n * TILE + nn] =
                            (float)acc_t[(size_t)t * TILE + nn] * half_to_float(ws2[n * TILE + nn]);
            }
        };

        auto run_tiled_multi = [&](const std::vector<int8_t>& b, int out_dim,
                                   std::vector<std::vector<int8_t>>* limbs,
                                   int kt_count, int limbs_n,
                                   const std::vector<float>& scale,
                                   const uint16_t* ws2,
                                   std::vector<float>& out) {
            const int nt = out_dim / TILE;
            out.assign((size_t)TOKENS * out_dim, 0.0f);
            std::vector<int64_t> acc64((size_t)TOKENS * TILE);
            for (int n = 0; n < nt; ++n) {
                std::fill(acc64.begin(), acc64.end(), 0);
                auto h0 = std::chrono::steady_clock::now();
                for (int kt = 0; kt < kt_count; ++kt) {
                    const int8_t* bb = b.data() + ((size_t)n * kt_count + kt) * TILE * TILE;
                    std::vector<int64_t> limb_sum((size_t)TILE * TILE, 0);
                    for (int l = 0; l < limbs_n; ++l) {
                        auto t0 = std::chrono::steady_clock::now();
                        bool ok = backend->run(TILE, TILE, TILE, limbs[l][kt].data(), bb, C.data(), &error);
                        auto t1 = std::chrono::steady_clock::now();
                        npu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                        if (!ok) throw std::runtime_error("npu multi: " + error);
                        const int mult = (l == 0) ? 1 : (l == 1) ? 64 : 4096;
                        for (size_t i = 0; i < (size_t)TILE * TILE; ++i)
                            limb_sum[i] += (int64_t)C[i] * mult;
                    }
for (int t = 0; t < TOKENS; ++t)
                        for (int nn = 0; nn < TILE; ++nn)
                            acc64[(size_t)t * TILE + nn] +=
                                (int64_t)std::llround((double)limb_sum[(size_t)t * TILE + nn] *
                                                      (double)scale[(size_t)t * kt_count + kt]);
                }
                auto h1 = std::chrono::steady_clock::now();
                host_ms += std::chrono::duration<double, std::milli>(h1 - h0).count();
                for (int t = 0; t < TOKENS; ++t)
                    for (int nn = 0; nn < TILE; ++nn)
                        out[(size_t)t * out_dim + n * TILE + nn] =
                            (float)acc64[(size_t)t * TILE + nn] * half_to_float(ws2[n * TILE + nn]);
            }
        };

        auto make_limbs = [&](const std::vector<float>& src, int kt_count,
                             std::vector<std::vector<int8_t>>* limbs,
                             std::vector<float>& scale) {
            scale.assign((size_t)TOKENS * kt_count, 0.0f);
            for (int l = 0; l < 3; ++l) limbs[l].resize(kt_count);
            for (int kt = 0; kt < kt_count; ++kt)
                for (int l = 0; l < 3; ++l) limbs[l][kt].assign((size_t)TILE * TILE, 0);
for (int t = 0; t < TOKENS; ++t)
                for (int kt = 0; kt < kt_count; ++kt) {
                    float amax = 0.0f;
                    for (int k = 0; k < TILE; ++k)
                        amax = std::max(amax, std::fabs(src[(size_t)t * HIDDEN + kt * TILE + k]));
                    float sc = std::max(amax, 1e-12f) / 32767.0f;
                    scale[(size_t)t * kt_count + kt] = sc;
                    for (int k = 0; k < TILE; ++k) {
                        int v = (int)std::lround(src[(size_t)t * HIDDEN + kt * TILE + k] / sc);
                        int a0 = v % 64; v /= 64;
                        int a1 = v % 64; v /= 64;
                        int a2 = v;
                        limbs[0][kt][(size_t)t * TILE + k] = (int8_t)a0;
                        limbs[1][kt][(size_t)t * TILE + k] = (int8_t)a1;
                        limbs[2][kt][(size_t)t * TILE + k] = (int8_t)a2;
                    }
                }
        };

        std::vector<float> norm_a, norm_r;
        auto n0 = std::chrono::steady_clock::now();
        rmsnorm(x, g1, norm_a, TOKENS, HIDDEN, EPS);
        rmsnorm(x, g1, norm_r, TOKENS, HIDDEN, EPS);
        norm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - n0).count();
        std::vector<float> a_scale;
        std::vector<std::vector<int8_t>> a_limbs[3];
        auto l0 = std::chrono::steady_clock::now();
        make_limbs(norm_a, 4, a_limbs, a_scale);
        host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count();

        std::vector<float> qa, ka, va;
        run_tiled_multi(qB, 2048, a_limbs, 4, QKV_LIMBS, a_scale, qs, qa);
        run_tiled_multi(kB, 1024, a_limbs, 4, QKV_LIMBS, a_scale, ks, ka);
        run_tiled_multi(vB, 1024, a_limbs, 4, QKV_LIMBS, a_scale, vs, va);

        auto qa_raw = qa;
        auto ka_raw = ka;
        qk_norm(qa, TOKENS, 16, 128, qnw, EPS);
        qk_norm(ka, TOKENS, 8, 128, knw, EPS);
        rope(qa, TOKENS, 16, 128, 1000000.0f);
        rope(ka, TOKENS, 8, 128, 1000000.0f);
        if (const char* kvdir = std::getenv("SX_KV_DIR")) {
            std::string kp = std::string(kvdir) + "/layer" + std::to_string(layer) + ".kv";
            sx::save_kv(kp, layer, ka, va, TOKENS, 8, 128);
        }
        std::vector<float> attn_a((size_t)TOKENS * 16 * 128);
        auto a0 = std::chrono::steady_clock::now();
        if (attention_gpu(qa.data(), ka.data(), va.data(), attn_a.data(), TOKENS, 16, 8, 128) != 0)
            throw std::runtime_error("attention_gpu failed");
        attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();

        std::vector<float> attn_scale;
        std::vector<std::vector<int8_t>> attn_limbs[3];
        auto l1 = std::chrono::steady_clock::now();
        make_limbs(attn_a, 4, attn_limbs, attn_scale);
        host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l1).count();
        std::vector<float> oa;
        run_tiled_multi(oB, 2048, attn_limbs, 4, QKV_LIMBS, attn_scale, os, oa);

        std::vector<float> xa((size_t)TOKENS * HIDDEN);
        for (int t = 0; t < TOKENS; ++t)
            for (int i = 0; i < HIDDEN; ++i) xa[(size_t)t * HIDDEN + i] = x[(size_t)t * HIDDEN + i] + oa[(size_t)t * HIDDEN + i];

        std::vector<float> n2a;
        rmsnorm(xa, g2, n2a, TOKENS, HIDDEN, EPS);
        auto n20 = std::chrono::steady_clock::now();
        std::vector<float> n2_scale((size_t)TOKENS * 4);
        std::vector<int16_t> n2_q16((size_t)TOKENS * HIDDEN);
        for (int t = 0; t < TOKENS; ++t)
            for (int kt = 0; kt < 4; ++kt) {
                float amax = 0.0f;
                for (int k = 0; k < TILE; ++k)
                    amax = std::max(amax, std::fabs(n2a[(size_t)t * HIDDEN + kt * TILE + k]));
                float sc = std::max(amax, 1e-12f) / 32767.0f;
                n2_scale[(size_t)t * 4 + kt] = sc;
                for (int k = 0; k < TILE; ++k)
                    n2_q16[(size_t)t * HIDDEN + kt * TILE + k] =
                        (int16_t)std::lround(n2a[(size_t)t * HIDDEN + kt * TILE + k] / sc);
            }
        std::vector<std::vector<int8_t>> n2_limbs[3];
        for (int l = 0; l < 3; ++l) n2_limbs[l].resize(4);
        for (int kt = 0; kt < 4; ++kt)
            for (int l = 0; l < 3; ++l) n2_limbs[l][kt].assign((size_t)TILE * TILE, 0);
        for (int t = 0; t < TOKENS; ++t)
            for (int kt = 0; kt < 4; ++kt)
                for (int k = 0; k < TILE; ++k) {
                    int v = n2_q16[(size_t)t * HIDDEN + kt * TILE + k];
                    int a0 = v % 64; v /= 64;
                    int a1 = v % 64; v /= 64;
                    int a2 = v;
                    n2_limbs[0][kt][(size_t)t * TILE + k] = (int8_t)a0;
                    n2_limbs[1][kt][(size_t)t * TILE + k] = (int8_t)a1;
                    n2_limbs[2][kt][(size_t)t * TILE + k] = (int8_t)a2;
                }

        host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - n20).count();
        std::vector<float> gate_a, up_a;
        run_tiled_multi(gB, INTER, n2_limbs, 4, LIMBS, n2_scale, reinterpret_cast<const uint16_t*>(f.base + gw->scale_offset), gate_a);
        run_tiled_multi(uB, INTER, n2_limbs, 4, LIMBS, n2_scale, reinterpret_cast<const uint16_t*>(f.base + uw->scale_offset), up_a);
        auto gate_raw = gate_a;
        auto up_raw = up_a;
        {
            float xm = 0.0f, nm = 0.0f, gm = 0.0f, um = 0.0f;
            for (float v : x) xm = std::max(xm, std::fabs(v));
            for (float v : n2a) nm = std::max(nm, std::fabs(v));
            for (float v : gate_raw) gm = std::max(gm, std::fabs(v));
            for (float v : up_raw) um = std::max(um, std::fabs(v));
            std::printf("  mag x=%.6g n2=%.6g gate=%.6g up=%.6g\n", xm, nm, gm, um);
        }
        for (size_t i = 0; i < gate_a.size(); ++i) {
            float v = gate_a[i];
            gate_a[i] = (v / (1.0f + std::exp(-v))) * up_a[i];
        }

        // int16 activation emulated by three int8 limbs:
        // q16 = a0 + 64*a1 + 4096*a2
        auto d20 = std::chrono::steady_clock::now();
        std::vector<float> dt_scale((size_t)TOKENS * 12);
        std::vector<int16_t> dt_q16((size_t)TOKENS * INTER);
        for (int t = 0; t < TOKENS; ++t)
            for (int kt = 0; kt < 12; ++kt) {
                float amax = 0.0f;
                for (int k = 0; k < TILE; ++k)
                    amax = std::max(amax, std::fabs(gate_a[(size_t)t * INTER + kt * TILE + k]));
                float sc = std::max(amax, 1e-12f) / 32767.0f;
                dt_scale[(size_t)t * 12 + kt] = sc;
                for (int k = 0; k < TILE; ++k)
                    dt_q16[(size_t)t * INTER + kt * TILE + k] =
                        (int16_t)std::lround(gate_a[(size_t)t * INTER + kt * TILE + k] / sc);
            }

        std::vector<std::vector<int8_t>> limb[3];
        for (int l = 0; l < 3; ++l) limb[l].resize(12);
        for (int kt = 0; kt < 12; ++kt)
            for (int l = 0; l < 3; ++l) limb[l][kt].assign((size_t)TILE * TILE, 0);
        for (int t = 0; t < TOKENS; ++t)
            for (int kt = 0; kt < 12; ++kt)
                for (int k = 0; k < TILE; ++k) {
                    int v = dt_q16[(size_t)t * INTER + kt * TILE + k];
                    int a0 = v % 64; v /= 64;
                    int a1 = v % 64; v /= 64;
                    int a2 = v;
                    limb[0][kt][(size_t)t * TILE + k] = (int8_t)a0;
                    limb[1][kt][(size_t)t * TILE + k] = (int8_t)a1;
                    limb[2][kt][(size_t)t * TILE + k] = (int8_t)a2;
                }

        host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d20).count();
        const uint16_t* dsw = reinterpret_cast<const uint16_t*>(f.base + dw->scale_offset);
        auto d30 = std::chrono::steady_clock::now();
        std::vector<float> down_a((size_t)TOKENS * HIDDEN, 0.0f);
        std::vector<int64_t> acc_d((size_t)TOKENS * TILE);
        for (int nt = 0; nt < 4; ++nt) {
            std::fill(acc_d.begin(), acc_d.end(), 0);
            for (int kt = 0; kt < 12; ++kt) {
                const int8_t* bb = dB.data() + ((size_t)nt * 12 + kt) * TILE * TILE;
                int64_t limb_sum[(size_t)TILE * TILE] = {0};
                for (int l = 0; l < LIMBS; ++l) {
                    auto t0 = std::chrono::steady_clock::now();
                    bool ok = backend->run(TILE, TILE, TILE, limb[l][kt].data(), bb, C.data(), &error);
                    auto t1 = std::chrono::steady_clock::now();
                    npu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (!ok) throw std::runtime_error("npu down limb: " + error);
                    const int mult = (l == 0) ? 1 : (l == 1) ? 64 : 4096;
                    for (size_t i = 0; i < (size_t)TILE * TILE; ++i)
                        limb_sum[i] += (int64_t)C[i] * mult;
                }
                for (int t = 0; t < TOKENS; ++t)
                    for (int n = 0; n < TILE; ++n)
                        acc_d[(size_t)t * TILE + n] +=
                            (int64_t)std::llround((double)limb_sum[(size_t)t * TILE + n] *
                                                  (double)dt_scale[(size_t)t * 12 + kt]);
            }
            for (int t = 0; t < TOKENS; ++t)
                for (int n = 0; n < TILE; ++n)
                    down_a[(size_t)t * HIDDEN + nt * TILE + n] =
                        (float)acc_d[(size_t)t * TILE + n] * half_to_float(dsw[nt * TILE + n]);
        }

        host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d30).count();
        std::vector<float> out((size_t)TOKENS * HIDDEN);
        for (int t = 0; t < TOKENS; ++t)
            for (int i = 0; i < HIDDEN; ++i) out[(size_t)t * HIDDEN + i] = xa[(size_t)t * HIDDEN + i] + down_a[(size_t)t * HIDDEN + i];

        // Reference only for the first REF_T tokens.
        std::vector<float> xr((size_t)REF_T * HIDDEN), nr((size_t)REF_T * HIDDEN);
        for (int t = 0; t < REF_T; ++t) {
            float ss = 0.0f;
            for (int i = 0; i < HIDDEN; ++i) { float v = xref_file[(size_t)t * HIDDEN + i]; ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / HIDDEN + EPS);
            for (int i = 0; i < HIDDEN; ++i) {
                xr[(size_t)t * HIDDEN + i] = xref_file[(size_t)t * HIDDEN + i];
                nr[(size_t)t * HIDDEN + i] = xref_file[(size_t)t * HIDDEN + i] * inv * g1[i];
            }
        }
        std::vector<float> qr((size_t)REF_T * 2048), kr((size_t)REF_T * 1024), vr((size_t)REF_T * 1024);
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < 2048; ++o) {
                double s = 0.0;
                for (int i = 0; i < HIDDEN; ++i)
                    s += (double)nr[(size_t)t * HIDDEN + i] * (double)qq[(size_t)o * HIDDEN + i] * (double)half_to_float(qs[o]);
                qr[(size_t)t * 2048 + o] = (float)s;
            }
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < 1024; ++o) {
                double s = 0.0;
                for (int i = 0; i < HIDDEN; ++i)
                    s += (double)nr[(size_t)t * HIDDEN + i] * (double)kq[(size_t)o * HIDDEN + i] * (double)half_to_float(ks[o]);
                kr[(size_t)t * 1024 + o] = (float)s;
            }
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < 1024; ++o) {
                double s = 0.0;
                for (int i = 0; i < HIDDEN; ++i)
                    s += (double)nr[(size_t)t * HIDDEN + i] * (double)vq[(size_t)o * HIDDEN + i] * (double)half_to_float(vs[o]);
                vr[(size_t)t * 1024 + o] = (float)s;
            }
        report("qkv_q", qa_raw, qr, 2048, REF_T);
        report("qkv_k", ka_raw, kr, 1024, REF_T);
        report("qkv_v", va, vr, 1024, REF_T);
        qk_norm(qr, REF_T, 16, 128, qnw, EPS);
        qk_norm(kr, REF_T, 8, 128, knw, EPS);
        rope(qr, REF_T, 16, 128, 1000000.0f);
        rope(kr, REF_T, 8, 128, 1000000.0f);
        auto attn_r = attention(qr, kr, vr, REF_T, 16, 8, 128);
        report("attn", attn_a, attn_r, 2048, REF_T);
        std::vector<float> orf((size_t)REF_T * HIDDEN);
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < HIDDEN; ++o) {
                double s = 0.0;
                for (int i = 0; i < HIDDEN; ++i)
                    s += (double)attn_r[(size_t)t * HIDDEN + i] * (double)oq[(size_t)o * HIDDEN + i] * (double)half_to_float(os[o]);
                orf[(size_t)t * HIDDEN + o] = (float)s;
            }

        report("o_proj", oa, orf, 2048, REF_T);
        std::vector<float> xar((size_t)REF_T * HIDDEN), n2r((size_t)REF_T * HIDDEN);
        for (int t = 0; t < REF_T; ++t) {
            for (int i = 0; i < HIDDEN; ++i) xar[(size_t)t * HIDDEN + i] = xr[(size_t)t * HIDDEN + i] + orf[(size_t)t * HIDDEN + i];
            float ss = 0.0f;
            for (int i = 0; i < HIDDEN; ++i) { float v = xar[(size_t)t * HIDDEN + i]; ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / HIDDEN + EPS);
            for (int i = 0; i < HIDDEN; ++i) n2r[(size_t)t * HIDDEN + i] = xar[(size_t)t * HIDDEN + i] * inv * g2[i];
        }
        report("post_norm", n2a, n2r, 2048, REF_T);

        const int8_t* gq = reinterpret_cast<const int8_t*>(f.base + gw->data_offset);
        const int8_t* uq = reinterpret_cast<const int8_t*>(f.base + uw->data_offset);
        const int8_t* dq = reinterpret_cast<const int8_t*>(f.base + dw->data_offset);
        const uint16_t* gsc = reinterpret_cast<const uint16_t*>(f.base + gw->scale_offset);
        const uint16_t* usc = reinterpret_cast<const uint16_t*>(f.base + uw->scale_offset);
        const uint16_t* dsc = reinterpret_cast<const uint16_t*>(f.base + dw->scale_offset);

        std::vector<float> gr((size_t)REF_T * INTER), ur((size_t)REF_T * INTER), dr((size_t)REF_T * HIDDEN);
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < INTER; ++o) {
                double gs2 = 0.0, us2 = 0.0;
                for (int i = 0; i < HIDDEN; ++i) {
                    gs2 += (double)n2r[(size_t)t * HIDDEN + i] * (double)gq[(size_t)o * HIDDEN + i] * (double)half_to_float(gsc[o]);
                    us2 += (double)n2r[(size_t)t * HIDDEN + i] * (double)uq[(size_t)o * HIDDEN + i] * (double)half_to_float(usc[o]);
                }
                gr[(size_t)t * INTER + o] = (float)gs2;
                ur[(size_t)t * INTER + o] = (float)us2;
            }
        auto gr_raw = gr;
        auto ur_raw = ur;
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < INTER; ++o) {
                float g = gr[(size_t)t * INTER + o];
                gr[(size_t)t * INTER + o] = (g / (1.0f + std::exp(-g))) * ur[(size_t)t * INTER + o];
            }
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < HIDDEN; ++o) {
                double s = 0.0;
                for (int i = 0; i < INTER; ++i)
                    s += (double)gr[(size_t)t * INTER + i] * (double)dq[(size_t)o * INTER + i] * (double)half_to_float(dsc[o]);
                dr[(size_t)t * HIDDEN + o] = (float)s;
            }

        for (int t = 0; t < REF_T; ++t) {
            float xm = 0, nm = 0, gm = 0, um = 0, am = 0;
            double dm = 0;
            for (int i = 0; i < HIDDEN; ++i) {
                xm = std::max(xm, std::fabs(x[(size_t)t * HIDDEN + i]));
                nm = std::max(nm, std::fabs(n2a[(size_t)t * HIDDEN + i]));
            }
            for (int i = 0; i < INTER; ++i) {
                gm = std::max(gm, std::fabs(gate_raw[(size_t)t * INTER + i]));
                um = std::max(um, std::fabs(up_raw[(size_t)t * INTER + i]));
                am = std::max(am, std::fabs(gate_a[(size_t)t * INTER + i]));
            }
            for (int i = 0; i < HIDDEN; ++i)
                dm = std::max(dm, (double)std::fabs((double)down_a[(size_t)t * HIDDEN + i] - (double)dr[(size_t)t * HIDDEN + i]));
            std::printf("  tok %d x=%.4g n2=%.4g gate=%.4g up=%.4g act=%.4g down_err=%.4g\n",
                        t, xm, nm, gm, um, am, dm);
        }

        // int16 activation simulation for down_proj.
        double d16 = 0.0;
        for (int t = 0; t < REF_T; ++t) {
            float amax = 0.0f;
            for (int k = 0; k < INTER; ++k) amax = std::max(amax, std::fabs(gate_a[(size_t)t * INTER + k]));
            float sc = std::max(amax, 1e-12f) / 32767.0f;
            for (int o = 0; o < HIDDEN; ++o) {
                double s16 = 0.0;
                for (int k = 0; k < INTER; ++k) {
                    int16_t qv = (int16_t)std::lround(gate_a[(size_t)t * INTER + k] / sc);
                    s16 += (double)qv * (double)dq[(size_t)o * INTER + k];
                }
                s16 *= (double)sc * (double)half_to_float(dsc[o]);
                d16 += std::fabs(s16 - dr[(size_t)t * HIDDEN + o]);
            }
        }
        std::printf("  down_int16    mean_abs=%.6g\n", d16 / ((double)REF_T * HIDDEN));

        for (int t = 0; t < REF_T; ++t) {
            auto argmax3 = [&](const std::vector<float>& a, const std::vector<float>& r,
                               int dim, int& idx, double& val, double& av, double& rv) {
                idx = -1; val = 0; av = 0; rv = 0;
                for (int i = 0; i < dim; ++i) {
                    double d = std::fabs((double)a[(size_t)t * dim + i] - (double)r[(size_t)t * dim + i]);
                    if (d > val) { val = d; idx = i; av = a[(size_t)t * dim + i]; rv = r[(size_t)t * dim + i]; }
                }
            };
            int gi, ui, ai, di; double gv, uv, avv, dv, ga, ua, aa, da, grv, urv, arv, drv;
            argmax3(gate_raw, gr_raw, INTER, gi, gv, ga, grv);
            argmax3(up_raw, ur_raw, INTER, ui, uv, ua, urv);
            argmax3(gate_a, gr, INTER, ai, avv, aa, arv);
            argmax3(down_a, dr, HIDDEN, di, dv, da, drv);
            std::printf("  arg t=%d gate[%d]=%.4g/%.4g d=%.4g | up[%d]=%.4g/%.4g d=%.4g | act[%d]=%.4g/%.4g d=%.4g | down[%d]=%.4g/%.4g d=%.4g\n",
                        t, gi, ga, grv, gv, ui, ua, urv, uv, ai, aa, arv, avv, di, da, drv, dv);
        }

        report("mlp_gate", gate_raw, gr_raw, INTER, REF_T);
        report("mlp_up", up_raw, ur_raw, INTER, REF_T);
        report("mlp_act", gate_a, gr, INTER, REF_T);
        report("mlp_down", down_a, dr, HIDDEN, REF_T);

        double max_abs = 0.0, mean_abs = 0.0, max_rel = 0.0;
        for (int t = 0; t < REF_T; ++t)
            for (int o = 0; o < HIDDEN; ++o) {
                double ref = xar[(size_t)t * HIDDEN + o] + dr[(size_t)t * HIDDEN + o];
                double d = std::fabs((double)out[(size_t)t * HIDDEN + o] - ref);
                max_abs = std::max(max_abs, d);
                max_rel = std::max(max_rel, d / std::max(1e-6, std::fabs(ref)));
                mean_abs += d;
            }
        mean_abs /= (double)REF_T * HIDDEN;
        std::printf("layer%d tokens=%d ref_tokens=%d max_abs=%.6g max_rel=%.6g mean_abs=%.6g\n",
                    layer, TOKENS, REF_T, max_abs, max_rel, mean_abs);
                std::string out_path = "/tmp/layer" + std::to_string(layer) + "_out.bin";
        FILE* fout = std::fopen(out_path.c_str(), "wb");
        if (fout) { std::fwrite(out.data(), sizeof(float), out.size(), fout); std::fclose(fout); }
        std::printf("pack_ms=%.3f npu_ms=%.3f host_ms=%.3f norm_ms=%.3f attn_ms=%.3f tok_per_s=%.1f gemm_calls=576\n",
                    pack_ms, npu_ms, host_ms, norm_ms, attn_ms, TOKENS * 1000.0 / npu_ms);
    }
        return 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
