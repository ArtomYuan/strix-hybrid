#include "sx/format.h"
#include "sx/npu_backend.h"
#include "sx/kv_cache.h"
// Bit-exact vectorised versions of the activation-quantisation and int64
// accumulation loops. The scalar code in this file stays the reference; the
// header explains why lround and the double->int64 cast have to be rebuilt by
// hand instead of using the rounding intrinsics.
#include "sx-vec.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <new>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" int attention_gpu(const float*, const float*, const float*, float*, int, int, int, int);

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Wall-clock accounting for one layer (and, summed, for the whole run).
//
// Every field is an independent bucket of measured wall time; the buckets are
// disjoint except for npu_wait_ms, which is a subset of npu_ms reported for
// diagnostics. wall_ms is the layer wall and is deliberately not part of
// accounted_ms(): unaccounted = wall - accounted and is never spread into
// another bucket.
struct Prof {
    double npu_ms = 0.0;        // every NPU call: start() + wait()
    double npu_wait_ms = 0.0;   // subset: the wait() half of npu_ms; every
                                // projection (down included) now alternates two
                                // slots, so start and wait are measured apart
    double quant_ms = 0.0;      // activation quantisation: amax search, lround(+division),
                                // limb split; includes the scale tensors
    double acc_ms = 0.0;        // int64 per-tile accumulation, per-token scale
                                // multiply, per-channel dequantisation
    double norm_ms = 0.0;       // both RMSNorms, qk_norm, RoPE
    double attn_ms = 0.0;       // HIP attention kernel call
    double pack_ms = 0.0;       // weight packing / cache load (pack_cached)
    double host_other_ms = 0.0; // everything else on the host: residual adds,
                                // SwiGLU, tensor allocations and copies, KV write,
                                // reference/diagnostic block, layer output write
    // host_other_ms is split into the four disjoint buckets below. Every host
    // span is partitioned where it is measured: the explicitly timed parts go to
    // io/residual/alloc and only the measured remainder of that same span goes to
    // host_misc. Nothing is spread across buckets after the fact.
    double io_ms = 0.0;         // layer input read + layer output write only
    double residual_ms = 0.0;   // the two residual adds
    double alloc_ms = 0.0;      // vector allocation / initialisation / copies
    double host_misc_ms = 0.0;  // remainder of each host span: SwiGLU, magnitude
                                // scans, bookkeeping, loop overhead
    long gemm_calls = 0;
    double wall_ms = 0.0;       // measured layer wall (not part of accounted_ms)

    double accounted_ms() const {
        return npu_ms + quant_ms + acc_ms + norm_ms + attn_ms + pack_ms + host_other_ms;
    }
    double unaccounted_ms() const { return wall_ms - accounted_ms(); }
    double host_split_sum_ms() const {
        return io_ms + residual_ms + alloc_ms + host_misc_ms;
    }
    double host_split_gap_ms() const { return host_other_ms - host_split_sum_ms(); }

    void add(const Prof& o) {
        npu_ms += o.npu_ms;
        npu_wait_ms += o.npu_wait_ms;
        quant_ms += o.quant_ms;
        acc_ms += o.acc_ms;
        norm_ms += o.norm_ms;
        attn_ms += o.attn_ms;
        pack_ms += o.pack_ms;
        host_other_ms += o.host_other_ms;
        io_ms += o.io_ms;
        residual_ms += o.residual_ms;
        alloc_ms += o.alloc_ms;
        host_misc_ms += o.host_misc_ms;
        gemm_calls += o.gemm_calls;
        wall_ms += o.wall_ms;
    }
};

// Close one host span: credit the outer bucket, the explicitly timed sub-parts
// and only the measured remainder to host_misc.
void close_host_span(Prof& p, double span_ms, double alloc_ms, double io_ms,
                     double residual_ms) {
    p.host_other_ms += span_ms;
    p.alloc_ms += alloc_ms;
    p.io_ms += io_ms;
    p.residual_ms += residual_ms;
    p.host_misc_ms += span_ms - alloc_ms - io_ms - residual_ms;
}

// 64-byte aligned allocation for the buffers that the vector kernels stream
// through: std::vector only guarantees 16-byte alignment, and unaligned 64-byte
// loads/stores (three limb read-backs, the accumulator) split every cache line.
template <typename T>
struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() = default;
    template <typename U> AlignedAlloc(const AlignedAlloc<U>&) {}
    T* allocate(std::size_t n) {
        void* p = nullptr;
        if (posix_memalign(&p, 64, n * sizeof(T)) != 0) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { std::free(p); }
    template <typename U> bool operator==(const AlignedAlloc<U>&) const { return true; }
    template <typename U> bool operator!=(const AlignedAlloc<U>&) const { return false; }
};
template <typename T> using AlignedVec = std::vector<T, AlignedAlloc<T>>;

// Exactness guard for the int32 accumulator in sx-vec.h.  A tile sums
// kt_count terms, each of which is a dequantised int16 dot product bounded by
// |sum_k w*a16| <= 512*128*32767 = 2147418112, so
//     |acc| <= kt_count * 2147418112 * max_scale,
// and kt_count * max_scale < 1 therefore keeps every intermediate sum inside
// int32.  The int64 kernel is used when the guard does not hold.
bool acc32_safe(const std::vector<float>& scale, int kt_count) {
    float m = 0.0f;
    for (float s : scale) m = std::max(m, s);
    return (double)kt_count * 2147418112.0 * (double)m < 2147483647.0;
}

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
    out.resize((size_t)tokens * cols);
    for (int t = 0; t < tokens; ++t) {
        float ss = 0.0f;
        for (int i = 0; i < cols; ++i) { float v = x[(size_t)t * cols + i]; ss += v * v; }
        float inv = 1.0f / std::sqrt(ss / cols + eps);
        for (int i = 0; i < cols; ++i)
            out[(size_t)t * cols + i] = x[(size_t)t * cols + i] * inv * gamma[i];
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

// One packed weight matrix. A cache hit is a read-only mapping of the cache
// file: the kernel maps the file's pages, so the layer loop touches the packed
// bytes in place instead of copying 48 MiB through a fresh vector on every
// request. The pack path (cache miss or cache disabled) keeps the freshly packed
// bytes in `owned`; only that path attempts the cache write.
struct PackedWeight {
    std::vector<int8_t> owned;  // pack path only
    void* map = nullptr;
    size_t map_bytes = 0;
    const int8_t* data = nullptr;

    PackedWeight() = default;
    PackedWeight(const PackedWeight&) = delete;
    PackedWeight& operator=(const PackedWeight&) = delete;
    PackedWeight(PackedWeight&& o) noexcept { take(o); }
    PackedWeight& operator=(PackedWeight&& o) noexcept {
        if (this != &o) { reset(); take(o); }
        return *this;
    }
    ~PackedWeight() { reset(); }

    void reset() {
        if (map) ::munmap(map, map_bytes);
        map = nullptr;
        map_bytes = 0;
        data = nullptr;
        owned.clear();
    }
    void take(PackedWeight& o) {
        owned = std::move(o.owned);
        map = o.map;
        map_bytes = o.map_bytes;
        data = map ? static_cast<const int8_t*>(map) : owned.data();
        o.map = nullptr;
        o.map_bytes = 0;
        o.data = nullptr;
    }
};

// Pack-cache counters. `mapped` counts hits (cache file mapped, no copy);
// `packed` counts the matrices that could not be mapped and went through
// pack_weight (cache disabled, file absent, wrong size, or mmap failed), so
// mapped + packed == one per matrix. Both are printed on the total line so a
// cache write is never silent.
struct PackStats {
    long mapped = 0;
    long packed = 0;
    double map_ms = 0.0;
};
PackStats g_pack;

// Map the cache file for one packed matrix. Returns a view over the mapping, or
// a null view when the file is absent, has the wrong size, or cannot be mapped;
// the caller then packs the matrix and attempts the cache write.
PackedWeight pack_cached(const int8_t* w, int out_dim, int in_dim, int tile,
                         const std::string& tag, const std::string& cache_dir) {
    const size_t n = (size_t)out_dim * in_dim;
    PackedWeight out;
    if (!cache_dir.empty()) {
        const std::string path = cache_dir + "/" + tag + ".bin";
        const auto t_map = Clock::now();
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st;
            // Exact size is the cache validity test. This is slightly stricter
            // than the old short-read test: fopen/fread accepted any file with
            // at least n readable bytes and used the first n, so an oversized
            // file was a hit there and is a repack here.
            if (::fstat(fd, &st) == 0 && (size_t)st.st_size == n) {
                // PROT_READ + MAP_PRIVATE: the kernel maps the file's pages
                // read-only, so the GEMM reads the packed bytes in place
                // instead of copying them through a fresh destination vector.
                // No MAP_POPULATE: with a warm page cache the demand faults map
                // the resident pages in batches (fault-around), while
                // pre-faulting every matrix up front measured ~30 ms slower per
                // request. With a cold page cache the first touch pays the file
                // read; that first touch is the GEMM's BO copy, so its cost
                // lands in npu_ms, not in pack_ms.
                void* p = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
                if (p != MAP_FAILED) {
                    ::close(fd);
                    out.map = p;
                    out.map_bytes = n;
                    out.data = static_cast<const int8_t*>(p);
                    ++g_pack.mapped;
                    g_pack.map_ms += ms_since(t_map);
                    return out;
                }
            }
            ::close(fd);
        }
        g_pack.map_ms += ms_since(t_map);
    }
    out.owned = pack_weight(w, out_dim, in_dim, tile);
    out.data = out.owned.data();
    ++g_pack.packed;
    if (!cache_dir.empty()) {
        std::FILE* f = std::fopen((cache_dir + "/" + tag + ".bin").c_str(), "wb");
        if (f) { std::fwrite(out.owned.data(), 1, n, f); std::fclose(f); }
    }
    return out;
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

// Host scratch reused by every layer. All of it is sized once, before the layer
// loop; each layer overwrites every buffer completely before reading it, so no
// zero-fill is needed after the initial sizing. Keeping the buffers alive is
// what removes the per-GEMM/per-layer allocation and memset churn. The packed
// weights are not scratch: a cache hit maps them and holds no copy at all.
struct Scratch {
    // activations and projections
    std::vector<float> x, xref_file;
    std::vector<float> norm_a;
    std::vector<float> qa, ka, va, oa, attn_a, xa, n2a, gate_a, up_a, down_a, out;
    // REF_T > 0 only: pre-normalisation copies for the reference report
    std::vector<float> qa_raw, ka_raw, gate_raw, up_raw;
    std::vector<float> a_scale, attn_scale, n2_scale, dt_scale;
    // One stacked activation per k tile: the FOLD int8 limb matrices are
    // stacked along M (`limb l` occupies rows [l*TILE, (l+1)*TILE)), so one
    // NPU call computes every limb of a tile instead of one call per limb.
    std::vector<std::vector<int8_t>> a_stack, attn_stack, n2_stack, dt_stack;
    std::vector<int16_t> n2_q16, dt_q16;
    // tiled GEMM scratch
    std::vector<int32_t> acc_t;
    AlignedVec<int64_t> acc64, acc_d;
    // Read-back buffer for one stacked call: FOLD row blocks of TILE x TILE
    // int32 results. The fused pass consumes them as c0 / c1 / c2; see sx-vec.h
    // for why the int32 limb sum is exact here (the reconstructed int16
    // activation is bounded by 32767, the int8 weights by 128 and a tile has
    // K = 512, so the sum is bounded by 512*128*32767).
    AlignedVec<int32_t> C_fold;
    // int32 accumulators for the tiles that pass acc32_safe(); the int64
    // accumulators remain for the tiles that do not.
    AlignedVec<int32_t> acc32, acc_d32;
};

} // namespace

int main(int argc, char** argv) {
    const auto t_proc0 = Clock::now();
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
    const int n_layers = layer_end - layer_begin;
    const char* cache_env = std::getenv("SX_PACK_CACHE");
    const std::string cache_dir = cache_env ? cache_env : "";
    const std::string cache_tag = std::to_string(std::hash<std::string>{}(argv[1]) % 1000000);

    constexpr int TOKENS = 512;
    constexpr int HIDDEN = 2048;
    constexpr int INTER = 6144;
    constexpr int TILE = 512;
    constexpr int REF_T = 0;
    constexpr int LIMBS = 3;     // one int16 activation -> three int8 limbs
    // All FOLD limbs of a tile are stacked along M and computed by one NPU call:
    // M = FOLD * TILE. The limb arithmetic (c0 + 64*c1 + 4096*c2) is unchanged;
    // only the number of backend calls drops by a factor of FOLD.
    constexpr int FOLD = LIMBS;
    constexpr float EPS = 1e-6f;

    sx::File f;
    auto backend = std::make_unique<sx::NpuXrtBackend>();
    std::string error;
    try {
        const auto t_load = Clock::now();
        f = sx::load(argv[1]);
        const double load_s = ms_since(t_load) / 1000.0;
        const auto t_validate = Clock::now();
        const bool crc_full = sx::validate(f);
        const double validate_s = ms_since(t_validate) / 1000.0;
        const auto t_open = Clock::now();
        if (!backend->open(argv[2], argv[3], &error)) {
            std::printf("npu open failed: %s\n", error.c_str());
            return 1;
        }
        const double open_s = ms_since(t_open) / 1000.0;

        // One-time sizing of the layer scratch (host: allocation). Every buffer
        // below is rewritten in place by every layer, so the layer loop never
        // allocates scratch again; the cost is printed on its own line because
        // it happens before the loop and is therefore not per-layer.
        Scratch sc;
        const auto t_scratch = Clock::now();
        sc.x.resize((size_t)TOKENS * HIDDEN);
        sc.xref_file.resize((size_t)REF_T * HIDDEN);
        sc.norm_a.resize((size_t)TOKENS * HIDDEN);
        sc.qa.resize((size_t)TOKENS * 2048);
        sc.ka.resize((size_t)TOKENS * 1024);
        sc.va.resize((size_t)TOKENS * 1024);
        sc.oa.resize((size_t)TOKENS * 2048);
        sc.attn_a.resize((size_t)TOKENS * 2048);
        sc.xa.resize((size_t)TOKENS * HIDDEN);
        sc.n2a.resize((size_t)TOKENS * HIDDEN);
        sc.gate_a.resize((size_t)TOKENS * INTER);
        sc.up_a.resize((size_t)TOKENS * INTER);
        sc.down_a.resize((size_t)TOKENS * HIDDEN);
        sc.out.resize((size_t)TOKENS * HIDDEN);
        if (REF_T > 0) {  // only the reference report reads these copies
            sc.qa_raw.resize((size_t)TOKENS * 2048);
            sc.ka_raw.resize((size_t)TOKENS * 1024);
            sc.gate_raw.resize((size_t)TOKENS * INTER);
            sc.up_raw.resize((size_t)TOKENS * INTER);
        }
        sc.a_scale.resize((size_t)TOKENS * 4);
        sc.attn_scale.resize((size_t)TOKENS * 4);
        sc.n2_scale.resize((size_t)TOKENS * 4);
        sc.dt_scale.resize((size_t)TOKENS * 12);
        sc.a_stack.resize(4);
        sc.attn_stack.resize(4);
        sc.n2_stack.resize(4);
        sc.dt_stack.resize(12);
        for (int kt = 0; kt < 4; ++kt) {
            sc.a_stack[kt].resize((size_t)FOLD * TILE * TILE);
            sc.attn_stack[kt].resize((size_t)FOLD * TILE * TILE);
            sc.n2_stack[kt].resize((size_t)FOLD * TILE * TILE);
        }
        for (int kt = 0; kt < 12; ++kt) sc.dt_stack[kt].resize((size_t)FOLD * TILE * TILE);
        sc.n2_q16.resize((size_t)TOKENS * HIDDEN);
        sc.dt_q16.resize((size_t)TOKENS * INTER);
        sc.acc_t.resize((size_t)TOKENS * TILE);
        sc.acc64.resize((size_t)TOKENS * TILE);
        sc.acc_d.resize((size_t)TOKENS * TILE);
        sc.acc32.resize((size_t)TOKENS * TILE);
        sc.acc_d32.resize((size_t)TOKENS * TILE);
        sc.C_fold.resize((size_t)FOLD * TILE * TILE);
        const double scratch_ms = ms_since(t_scratch);
        std::printf("scratch prealloc_ms=%.3f\n", scratch_ms);

        // Limb stacks are sized once above; the split loops write every element,
        // so this only ever grows a buffer that is still empty.
        auto ensure_stack = [&](std::vector<int8_t>& v) {
            if (v.size() != (size_t)FOLD * TILE * TILE) v.resize((size_t)FOLD * TILE * TILE);
        };

    Prof total;
    for (int layer = layer_begin; layer < layer_end; ++layer) {
    Prof p;
    const auto t_layer0 = Clock::now();
    std::string input_path = argv[5];
    if (all && layer > 0) input_path = "/tmp/layer" + std::to_string(layer - 1) + "_out.bin";
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";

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

        // Layer scratch (host: aliases into the buffers sized before the loop).
        auto& x = sc.x;
        auto& xref_file = sc.xref_file;
        {
            const auto t_in = Clock::now();
            double in_alloc = 0.0, in_io = 0.0;
            {
                const auto ta = Clock::now();
                x.resize((size_t)TOKENS * HIDDEN);
                in_alloc += ms_since(ta);
            }
            {
                const auto tio = Clock::now();
                FILE* fi = std::fopen(input_path.c_str(), "rb");
                if (!fi) { std::printf("missing input_path\n"); return 1; }
                if (std::fread(x.data(), sizeof(float), x.size(), fi) != x.size()) { std::printf("short layer0 out\n"); return 1; }
                std::fclose(fi);
                in_io += ms_since(tio);
            }
            {
                const auto ta = Clock::now();
                xref_file.resize((size_t)REF_T * HIDDEN);
                in_alloc += ms_since(ta);
            }
            {
                const auto tio = Clock::now();
                FILE* fr = std::fopen(input_path.c_str(), "rb");
                if (!fr) { std::printf("missing input_path\n"); return 1; }
                if (std::fread(xref_file.data(), sizeof(float), xref_file.size(), fr) != xref_file.size()) { std::printf("short layer0 out\n"); return 1; }
                std::fclose(fr);
                in_io += ms_since(tio);
            }
            close_host_span(p, ms_since(t_in), in_alloc, in_io, 0.0);
        }

        // weight packing (pack_ms): cache hits map the file, misses pack+write
        PackedWeight qB, kB, vB, oB, gB, uB, dB;
        {
            const auto t_pack = Clock::now();
            qB = pack_cached(qq, 2048, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_q", cache_dir);
            kB = pack_cached(kq, 1024, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_k", cache_dir);
            vB = pack_cached(vq, 1024, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_v", cache_dir);
            oB = pack_cached(oq, 2048, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_o", cache_dir);
            gB = pack_cached(reinterpret_cast<const int8_t*>(f.base + gw->data_offset), INTER, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_g", cache_dir);
            uB = pack_cached(reinterpret_cast<const int8_t*>(f.base + uw->data_offset), INTER, HIDDEN, TILE, cache_tag + "_" + std::to_string(layer) + "_u", cache_dir);
            dB = pack_cached(reinterpret_cast<const int8_t*>(f.base + dw->data_offset), HIDDEN, INTER, TILE, cache_tag + "_" + std::to_string(layer) + "_d", cache_dir);
            p.pack_ms += ms_since(t_pack);
        }

        // GEMM scratch (host: aliases into the buffers sized before the loop)
        auto& acc_t = sc.acc_t;
        {
            const auto t_buf = Clock::now();
            double buf_alloc = 0.0;
            {
                const auto ta = Clock::now();
                acc_t.resize((size_t)TOKENS * TILE);
                buf_alloc += ms_since(ta);
            }
            close_host_span(p, ms_since(t_buf), buf_alloc, 0.0, 0.0);
        }

        // Pipelined stacked int8 GEMM: one call per (n tile, k tile) computes
        // all FOLD limbs at once (M = FOLD*TILE), start + wait in two slots.
        // npu_ms counts every NPU call (start and wait); npu_wait_ms keeps the
        // wait-only part for the report; start() submission/BO copies stay in
        // npu_ms because they are inside the NPU call. The rest of the function
        // (buffer fills, bookkeeping) is host_other.
        auto run_tiled_multi = [&](const PackedWeight& b, int out_dim,
                                   std::vector<std::vector<int8_t>>& stack,
                                   int kt_count,
                                   const std::vector<float>& scale,
                                   const uint16_t* ws2,
                                   std::vector<float>& out) {
            const auto t_fn = Clock::now();
            double fn_npu = 0.0, fn_wait = 0.0, fn_acc = 0.0, fn_alloc = 0.0;
            const int nt = out_dim / TILE;
            {
                const auto ta = Clock::now();
                out.resize((size_t)TOKENS * out_dim);
                fn_alloc += ms_since(ta);
            }
            // C_fold is the read-back scratch sized before the layer loop: one
            // FOLD*TILE x TILE int32 block per started call. The BO slots
            // alternate, but a read-back is consumed before the next wait, so a
            // single buffer is enough.
            auto& acc64 = sc.acc64;
            auto& acc32 = sc.acc32;
            auto& C_fold = sc.C_fold;
            const bool use32 = acc32_safe(scale, kt_count);
            struct Pending { int n = -1, kt = -1; };
            for (int n = 0; n < nt; ++n) {
                Pending prev;
                int prev_slot = -1;
                int count = 0;
                auto flush_prev = [&]() {
                    if (prev.n < 0) return;
                    const auto tw = Clock::now();
                    if (!backend->wait(prev_slot, C_fold.data(), &error))
                        throw std::runtime_error("npu wait: " + error);
                    fn_wait += ms_since(tw);
                    const auto ta = Clock::now();
                    // Rows [0, TILE) hold c0, [TILE, 2*TILE) c1,
                    // [2*TILE, 3*TILE) c2. One fused pass builds the int32 limb
                    // sum, applies the per-token scale, accumulates, and on the
                    // last kt dequantises.
                    const int32_t* c0 = C_fold.data();
                    const int32_t* c1 = C_fold.data() + (size_t)TILE * TILE;
                    const int32_t* c2 = C_fold.data() + 2 * (size_t)TILE * TILE;
                    const bool first_kt = (prev.kt == 0);
                    const bool last_kt = (prev.kt == kt_count - 1);
                    if (use32) {
                        for (int t = 0; t < TOKENS; ++t)
                            sxvec::acc_fuse012_i32(
                                acc32.data() + (size_t)t * TILE,
                                c0 + (size_t)t * TILE,
                                c1 + (size_t)t * TILE,
                                c2 + (size_t)t * TILE, TILE,
                                (double)scale[(size_t)t * kt_count + prev.kt],
                                first_kt,
                                last_kt ? out.data() + (size_t)t * out_dim + (size_t)n * TILE
                                        : nullptr,
                                last_kt ? ws2 + (size_t)n * TILE : nullptr);
                    } else {
                        for (int t = 0; t < TOKENS; ++t)
                            sxvec::acc_fuse012(
                                acc64.data() + (size_t)t * TILE,
                                c0 + (size_t)t * TILE,
                                c1 + (size_t)t * TILE,
                                c2 + (size_t)t * TILE, TILE,
                                (double)scale[(size_t)t * kt_count + prev.kt],
                                first_kt,
                                last_kt ? out.data() + (size_t)t * out_dim + (size_t)n * TILE
                                        : nullptr,
                                last_kt ? ws2 + (size_t)n * TILE : nullptr);
                    }
                    fn_acc += ms_since(ta);
                    prev.n = -1;
                };
                for (int kt = 0; kt < kt_count; ++kt) {
                    const int8_t* bb = b.data + ((size_t)n * kt_count + kt) * TILE * TILE;
                    const int slot = count & 1;
                    const auto ts = Clock::now();
                    if (!backend->start(slot, FOLD * TILE, TILE, TILE,
                                        stack[kt].data(), bb, &error))
                        throw std::runtime_error("npu start: " + error);
                    fn_npu += ms_since(ts);
                    ++p.gemm_calls;
                    flush_prev();
                    if (prev.n < 0) {
                        prev.n = n; prev.kt = kt;
                    }
                    prev_slot = slot;
                    ++count;
                }
                flush_prev();
            }
            const double fn_span = ms_since(t_fn);
            fn_npu += fn_wait;
            p.npu_ms += fn_npu;
            p.npu_wait_ms += fn_wait;
            p.acc_ms += fn_acc;
            p.host_other_ms += fn_span - fn_npu - fn_acc;
            p.alloc_ms += fn_alloc;
            p.host_misc_ms += fn_span - fn_npu - fn_acc - fn_alloc;
        };

        // Activation -> int16 -> three int8 limbs, stacked along M: one NPU
        // call per (n tile, k tile) computes all FOLD limbs. Quantisation and
        // limb splitting are unchanged, so layer outputs stay bit-identical.
        auto make_limbs = [&](const std::vector<float>& src, int kt_count,
                             std::vector<std::vector<int8_t>>& stack,
                             std::vector<float>& scale) {
            const auto t_ml = Clock::now();
            double ml_quant = 0.0, ml_alloc = 0.0;
            scale.resize((size_t)TOKENS * kt_count);
            {
                const auto ta = Clock::now();
                for (int kt = 0; kt < kt_count; ++kt) ensure_stack(stack[kt]);
                ml_alloc += ms_since(ta);
            }
            const auto tq = Clock::now();
            for (int t = 0; t < TOKENS; ++t)
                for (int kt = 0; kt < kt_count; ++kt) {
                    const size_t off = (size_t)t * HIDDEN + (size_t)kt * TILE;
                    int8_t* base = stack[kt].data();
                    sxvec::quant_limbs(src.data() + off, TILE,
                                       &scale[(size_t)t * kt_count + kt],
                                       base + (size_t)t * TILE,
                                       base + (size_t)(TILE + t) * TILE,
                                       base + (size_t)(2 * TILE + t) * TILE);
                }
            ml_quant += ms_since(tq);
            const double ml_span = ms_since(t_ml);
            p.quant_ms += ml_quant;
            p.host_other_ms += ml_span - ml_quant;
            p.alloc_ms += ml_alloc;
            p.host_misc_ms += ml_span - ml_quant - ml_alloc;
        };

        auto& norm_a = sc.norm_a;
        {
            const auto t_norm = Clock::now();
            rmsnorm(x, g1, norm_a, TOKENS, HIDDEN, EPS);
            p.norm_ms += ms_since(t_norm);
        }
        auto& a_scale = sc.a_scale;
        auto& a_stack = sc.a_stack;
        make_limbs(norm_a, 4, a_stack, a_scale);

        auto& qa = sc.qa;
        auto& ka = sc.ka;
        auto& va = sc.va;
        run_tiled_multi(qB, 2048, a_stack, 4, a_scale, qs, qa);
        run_tiled_multi(kB, 1024, a_stack, 4, a_scale, ks, ka);
        run_tiled_multi(vB, 1024, a_stack, 4, a_scale, vs, va);

        auto& qa_raw = sc.qa_raw;
        auto& ka_raw = sc.ka_raw;
        // Pre-norm copies feed only the REF_T > 0 report; with REF_T == 0 the
        // whole block below is dead and must not pay for a 6 MiB copy.
        if (REF_T > 0) {
            const auto t_copy = Clock::now();
            qa_raw = qa;
            ka_raw = ka;
            const double copy_span = ms_since(t_copy);
            close_host_span(p, copy_span, copy_span, 0.0, 0.0);
        }
        {
            const auto t_norm = Clock::now();
            qk_norm(qa, TOKENS, 16, 128, qnw, EPS);
            qk_norm(ka, TOKENS, 8, 128, knw, EPS);
            rope(qa, TOKENS, 16, 128, 1000000.0f);
            rope(ka, TOKENS, 8, 128, 1000000.0f);
            p.norm_ms += ms_since(t_norm);
        }
        if (const char* kvdir = std::getenv("SX_KV_DIR")) {
            const auto t_kv = Clock::now();
            std::string kp = std::string(kvdir) + "/layer" + std::to_string(layer) + ".kv";
            sx::save_kv(kp, layer, ka, va, TOKENS, 8, 128);
            const double kv_span = ms_since(t_kv);
            close_host_span(p, kv_span, 0.0, kv_span, 0.0);
        }
        auto& attn_a = sc.attn_a;
        {
            const auto t_alloc = Clock::now();
            attn_a.resize((size_t)TOKENS * 16 * 128);
            const double alloc_span = ms_since(t_alloc);
            close_host_span(p, alloc_span, alloc_span, 0.0, 0.0);
        }
        {
            const auto t_attn = Clock::now();
            if (attention_gpu(qa.data(), ka.data(), va.data(), attn_a.data(), TOKENS, 16, 8, 128) != 0)
                throw std::runtime_error("attention_gpu failed");
            p.attn_ms += ms_since(t_attn);
        }

        auto& attn_scale = sc.attn_scale;
        auto& attn_stack = sc.attn_stack;
        make_limbs(attn_a, 4, attn_stack, attn_scale);
        auto& oa = sc.oa;
        run_tiled_multi(oB, 2048, attn_stack, 4, attn_scale, os, oa);

        auto& xa = sc.xa;
        {
            const auto t_res = Clock::now();
            double res_alloc = 0.0, res_add = 0.0;
            {
                const auto ta = Clock::now();
                xa.resize((size_t)TOKENS * HIDDEN);
                res_alloc += ms_since(ta);
            }
            {
                const auto tr = Clock::now();
                for (int t = 0; t < TOKENS; ++t)
                    for (int i = 0; i < HIDDEN; ++i) xa[(size_t)t * HIDDEN + i] = x[(size_t)t * HIDDEN + i] + oa[(size_t)t * HIDDEN + i];
                res_add += ms_since(tr);
            }
            close_host_span(p, ms_since(t_res), res_alloc, 0.0, res_add);
        }

        auto& n2a = sc.n2a;
        {
            const auto t_norm = Clock::now();
            rmsnorm(xa, g2, n2a, TOKENS, HIDDEN, EPS);
            p.norm_ms += ms_since(t_norm);
        }

        // gate/up activation quantisation (int16 -> three int8 limbs, stacked on M)
        auto& n2_scale = sc.n2_scale;
        auto& n2_stack = sc.n2_stack;
        {
            const auto t_n2 = Clock::now();
            double n2_quant = 0.0, n2_alloc = 0.0;
            auto& n2_q16 = sc.n2_q16;
            {
                const auto ta = Clock::now();
                n2_scale.resize((size_t)TOKENS * 4);
                n2_q16.resize((size_t)TOKENS * HIDDEN);
                n2_alloc += ms_since(ta);
            }
            const auto tq = Clock::now();
            for (int t = 0; t < TOKENS; ++t)
                for (int kt = 0; kt < 4; ++kt) {
                    const size_t off = (size_t)t * HIDDEN + (size_t)kt * TILE;
                    sxvec::quant_i16(n2a.data() + off, TILE,
                                     &n2_scale[(size_t)t * 4 + kt],
                                     n2_q16.data() + off);
                }
            n2_quant += ms_since(tq);
            {
                const auto ta = Clock::now();
                for (int kt = 0; kt < 4; ++kt) ensure_stack(n2_stack[kt]);
                n2_alloc += ms_since(ta);
            }
            const auto tq2 = Clock::now();
            for (int t = 0; t < TOKENS; ++t)
                for (int kt = 0; kt < 4; ++kt) {
                    const size_t off = (size_t)t * HIDDEN + (size_t)kt * TILE;
                    int8_t* base = n2_stack[kt].data();
                    sxvec::split_i16_limbs(n2_q16.data() + off, TILE,
                                           base + (size_t)t * TILE,
                                           base + (size_t)(TILE + t) * TILE,
                                           base + (size_t)(2 * TILE + t) * TILE);
                }
            n2_quant += ms_since(tq2);
            const double n2_span = ms_since(t_n2);
            p.quant_ms += n2_quant;
            p.host_other_ms += n2_span - n2_quant;
            p.alloc_ms += n2_alloc;
            p.host_misc_ms += n2_span - n2_quant - n2_alloc;
        }

        auto& gate_a = sc.gate_a;
        auto& up_a = sc.up_a;
        run_tiled_multi(gB, INTER, n2_stack, 4, n2_scale, reinterpret_cast<const uint16_t*>(f.base + gw->scale_offset), gate_a);
        run_tiled_multi(uB, INTER, n2_stack, 4, n2_scale, reinterpret_cast<const uint16_t*>(f.base + uw->scale_offset), up_a);

        auto& gate_raw = sc.gate_raw;
        auto& up_raw = sc.up_raw;
        {
            // Max-magnitude diagnostic on the pre-activation gate/up values,
            // read straight from the projections instead of from a copy.
            const auto t_mag = Clock::now();
            float xm = 0.0f, nm = 0.0f, gm = 0.0f, um = 0.0f;
            for (float v : x) xm = std::max(xm, std::fabs(v));
            for (float v : n2a) nm = std::max(nm, std::fabs(v));
            for (float v : gate_a) gm = std::max(gm, std::fabs(v));
            for (float v : up_a) um = std::max(um, std::fabs(v));
            std::printf("  mag x=%.6g n2=%.6g gate=%.6g up=%.6g\n", xm, nm, gm, um);
            const double mag_span = ms_since(t_mag);
            close_host_span(p, mag_span, 0.0, 0.0, 0.0);
        }
        // The REF_T > 0 report compares the pre-activation values, so copy them
        // before SwiGLU overwrites gate_a; REF_T == 0 never reads them.
        if (REF_T > 0) {
            const auto t_copy = Clock::now();
            gate_raw = gate_a;
            up_raw = up_a;
            const double copy_span = ms_since(t_copy);
            close_host_span(p, copy_span, copy_span, 0.0, 0.0);
        }
        {
            const auto t_act = Clock::now();
            for (size_t i = 0; i < gate_a.size(); ++i) {
                float v = gate_a[i];
                gate_a[i] = (v / (1.0f + std::exp(-v))) * up_a[i];
            }
            const double act_span = ms_since(t_act);
            close_host_span(p, act_span, 0.0, 0.0, 0.0);
        }

        // down activation quantisation (int16 -> three int8 limbs, stacked on M)
        auto& dt_scale = sc.dt_scale;
        auto& dt_stack = sc.dt_stack;
        {
            const auto t_dt = Clock::now();
            double dt_quant = 0.0, dt_alloc = 0.0;
            auto& dt_q16 = sc.dt_q16;
            {
                const auto ta = Clock::now();
                dt_scale.resize((size_t)TOKENS * 12);
                dt_q16.resize((size_t)TOKENS * INTER);
                dt_alloc += ms_since(ta);
            }
            const auto tq = Clock::now();
            for (int t = 0; t < TOKENS; ++t)
                for (int kt = 0; kt < 12; ++kt) {
                    const size_t off = (size_t)t * INTER + (size_t)kt * TILE;
                    sxvec::quant_i16(gate_a.data() + off, TILE,
                                     &dt_scale[(size_t)t * 12 + kt],
                                     dt_q16.data() + off);
                }
            dt_quant += ms_since(tq);
            {
                const auto ta = Clock::now();
                for (int kt = 0; kt < 12; ++kt) ensure_stack(dt_stack[kt]);
                dt_alloc += ms_since(ta);
            }
            const auto tq2 = Clock::now();
            for (int t = 0; t < TOKENS; ++t)
                for (int kt = 0; kt < 12; ++kt) {
                    const size_t off = (size_t)t * INTER + (size_t)kt * TILE;
                    int8_t* base = dt_stack[kt].data();
                    sxvec::split_i16_limbs(dt_q16.data() + off, TILE,
                                           base + (size_t)t * TILE,
                                           base + (size_t)(TILE + t) * TILE,
                                           base + (size_t)(2 * TILE + t) * TILE);
                }
            dt_quant += ms_since(tq2);
            const double dt_span = ms_since(t_dt);
            p.quant_ms += dt_quant;
            p.host_other_ms += dt_span - dt_quant;
            p.alloc_ms += dt_alloc;
            p.host_misc_ms += dt_span - dt_quant - dt_alloc;
        }

        const uint16_t* dsw = reinterpret_cast<const uint16_t*>(f.base + dw->scale_offset);
        auto& down_a = sc.down_a;
        auto& acc_d = sc.acc_d;
        auto& acc_d32 = sc.acc_d32;
        auto& C_fold = sc.C_fold;
        const bool use32_down = acc32_safe(dt_scale, 12);
        {
            const auto t_down = Clock::now();
            double down_npu = 0.0, down_acc = 0.0, down_alloc = 0.0;
            {
                const auto ta = Clock::now();
                down_a.resize((size_t)TOKENS * HIDDEN);
                acc_d.resize((size_t)TOKENS * TILE);
                down_alloc += ms_since(ta);
            }
            // Same two-slot pipeline as run_tiled_multi: keep one stacked call
            // in flight while the previous read-back is fused. run() would
            // serialise submit and wait and cost an extra ~160 us per call.
            struct Pending { int nt = -1, kt = -1; };
            Pending prev;
            int prev_slot = -1;
            int count = 0;
            double down_wait = 0.0;
            auto flush_prev = [&]() {
                if (prev.nt < 0) return;
                const auto tw = Clock::now();
                if (!backend->wait(prev_slot, C_fold.data(), &error))
                    throw std::runtime_error("npu down wait: " + error);
                down_wait += ms_since(tw);
                const auto ta2 = Clock::now();
                const bool first_kt = (prev.kt == 0);
                const bool last_kt = (prev.kt == 11);
                const int32_t* c0 = C_fold.data();
                const int32_t* c1 = C_fold.data() + (size_t)TILE * TILE;
                const int32_t* c2 = C_fold.data() + 2 * (size_t)TILE * TILE;
                for (int t = 0; t < TOKENS; ++t) {
                    const double sc = (double)dt_scale[(size_t)t * 12 + prev.kt];
                    float* orow = last_kt
                        ? down_a.data() + (size_t)t * HIDDEN + (size_t)prev.nt * TILE
                        : nullptr;
                    const uint16_t* wrow = last_kt ? dsw + (size_t)prev.nt * TILE : nullptr;
                    if (use32_down)
                        sxvec::acc_fuse012_i32(
                            acc_d32.data() + (size_t)t * TILE,
                            c0 + (size_t)t * TILE,
                            c1 + (size_t)t * TILE,
                            c2 + (size_t)t * TILE, TILE,
                            sc, first_kt, orow, wrow);
                    else
                        sxvec::acc_fuse012(
                            acc_d.data() + (size_t)t * TILE,
                            c0 + (size_t)t * TILE,
                            c1 + (size_t)t * TILE,
                            c2 + (size_t)t * TILE, TILE,
                            sc, first_kt, orow, wrow);
                }
                down_acc += ms_since(ta2);
                prev.nt = -1;
            };
            for (int nt = 0; nt < 4; ++nt) {
                for (int kt = 0; kt < 12; ++kt) {
                    const int8_t* bb = dB.data + ((size_t)nt * 12 + kt) * TILE * TILE;
                    const int slot = count & 1;
                    const auto ts = Clock::now();
                    if (!backend->start(slot, FOLD * TILE, TILE, TILE,
                                        dt_stack[kt].data(), bb, &error))
                        throw std::runtime_error("npu down start: " + error);
                    down_npu += ms_since(ts);
                    ++p.gemm_calls;
                    flush_prev();
                    if (prev.nt < 0) {
                        prev.nt = nt; prev.kt = kt;
                    }
                    prev_slot = slot;
                    ++count;
                }
            }
            flush_prev();
            // down now uses the same start/wait split as the pipelined
            // projections: npu_ms is start + wait, npu_wait_ms only the wait.
            const double down_npu_total = down_npu + down_wait;
            p.npu_ms += down_npu_total;
            p.npu_wait_ms += down_wait;
            p.acc_ms += down_acc;
            const double down_span = ms_since(t_down);
            p.host_other_ms += down_span - down_npu_total - down_acc;
            p.alloc_ms += down_alloc;
            p.host_misc_ms += down_span - down_npu_total - down_acc - down_alloc;
        }

        auto& out = sc.out;
        {
            const auto t_res = Clock::now();
            double out_alloc = 0.0, out_add = 0.0;
            {
                const auto ta = Clock::now();
                out.resize((size_t)TOKENS * HIDDEN);
                out_alloc += ms_since(ta);
            }
            {
                const auto tr = Clock::now();
                for (int t = 0; t < TOKENS; ++t)
                    for (int i = 0; i < HIDDEN; ++i) out[(size_t)t * HIDDEN + i] = xa[(size_t)t * HIDDEN + i] + down_a[(size_t)t * HIDDEN + i];
                out_add += ms_since(tr);
            }
            close_host_span(p, ms_since(t_res), out_alloc, 0.0, out_add);
        }

        // Reference only for the first REF_T tokens (REF_T == 0: diagnostics only).
        {
            const auto t_ref = Clock::now();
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
            const double ref_span = ms_since(t_ref);
            close_host_span(p, ref_span, 0.0, 0.0, 0.0);
        }

        std::string out_path = "/tmp/layer" + std::to_string(layer) + "_out.bin";
        {
            const auto t_write = Clock::now();
            FILE* fout = std::fopen(out_path.c_str(), "wb");
            if (fout) { std::fwrite(out.data(), sizeof(float), out.size(), fout); std::fclose(fout); }
            const double write_span = ms_since(t_write);
            close_host_span(p, write_span, 0.0, write_span, 0.0);
        }

        p.wall_ms = ms_since(t_layer0);
        const double unaccounted = p.unaccounted_ms();
        std::printf("prof layer=%d wall_ms=%.3f npu_ms=%.3f npu_wait_ms=%.3f quant_ms=%.3f acc_ms=%.3f norm_ms=%.3f attn_ms=%.3f pack_ms=%.3f host_other_ms=%.3f host_io_ms=%.3f host_residual_ms=%.3f host_alloc_ms=%.3f host_misc_ms=%.3f gemm_calls=%ld unaccounted_ms=%.3f\n",
                    layer, p.wall_ms, p.npu_ms, p.npu_wait_ms, p.quant_ms, p.acc_ms,
                    p.norm_ms, p.attn_ms, p.pack_ms, p.host_other_ms,
                    p.io_ms, p.residual_ms, p.alloc_ms, p.host_misc_ms,
                    p.gemm_calls, unaccounted);
        total.add(p);
    }
        const double wall_s = total.wall_ms / 1000.0;
        const double unaccounted = total.wall_ms - total.accounted_ms();
        const double pct = total.wall_ms > 0.0 ? 100.0 * unaccounted / total.wall_ms : 0.0;
        const double process_wall_s = ms_since(t_proc0) / 1000.0;
        const double outside_loop_ms = process_wall_s * 1000.0 - total.wall_ms;
        // pack_mapped is the number of matrices read through a cache mapping and
        // pack_misses the number that could not be mapped and went through
        // pack_weight (cache disabled, file absent, wrong size, or mmap failed);
        // mapped + misses == one per matrix. pack_map_ms is the open/fstat/mmap
        // part of pack_ms, so a cold or broken cache shows up as a non-zero
        // miss count instead of an unexplained pack_ms jump. The page-fault cost
        // of first touching a mapped matrix is not here: the first touch is the
        // GEMM's BO copy in NpuXrtBackend::start(), so it is measured in npu_ms.
        std::printf("total layers=%d wall_s=%.3f npu_ms=%.3f quant_ms=%.3f acc_ms=%.3f norm_ms=%.3f attn_ms=%.3f pack_ms=%.3f host_other_ms=%.3f host_io_ms=%.3f host_residual_ms=%.3f host_alloc_ms=%.3f host_misc_ms=%.3f gemm_calls=%ld unaccounted_ms=%.3f load_ms=%.3f validate_ms=%.3f crc_full=%d open_ms=%.3f pack_mapped=%ld pack_misses=%ld pack_map_ms=%.3f\n",
                    n_layers, wall_s, total.npu_ms, total.quant_ms, total.acc_ms,
                    total.norm_ms, total.attn_ms, total.pack_ms, total.host_other_ms,
                    total.io_ms, total.residual_ms, total.alloc_ms, total.host_misc_ms,
                    total.gemm_calls, unaccounted, load_s * 1000.0, validate_s * 1000.0,
                    crc_full ? 1 : 0, open_s * 1000.0,
                    g_pack.mapped, g_pack.packed, g_pack.map_ms);
        const double split_sum = total.host_split_sum_ms();
        const double split_gap = total.host_split_gap_ms();
        const double split_gap_pct = total.host_other_ms > 0.0
            ? 100.0 * split_gap / total.host_other_ms : 0.0;
        std::printf("extra unaccounted_vs_wall_pct=%.3f npu_wait_ms=%.3f tok_per_s=%.1f tokens=%d outside_loop_ms=%.3f process_wall_s=%.3f host_split_sum_ms=%.3f host_split_gap_ms=%.6f host_split_gap_pct=%.6f\n",
                    pct, total.npu_wait_ms, TOKENS / wall_s, TOKENS,
                    outside_loop_ms, process_wall_s,
                    split_sum, split_gap, split_gap_pct);
        return 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
