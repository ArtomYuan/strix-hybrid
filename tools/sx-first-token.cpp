// Final norm + lm_head for one hidden row, straight from the .sx weights.
//
//   sx-first-token <model.sx> <hidden.bin> <row> [--topk N] [--logits out.bin]
//
// <hidden.bin> is the 512x2048 f32 prefill hidden that the NPU path writes for
// the last transformer layer. <row> selects one row (negative indexes from the
// end, matching numpy). The tool applies model.norm.weight with RMSNorm
// (eps 1e-6) and then a per-output-channel int8 GEMV over lm_head.weight,
// printing the argmax token, its top-k ids and timings.
//
// This replaces the torch subprocess on the Arc card: no second machine, no
// second copy of the weights, no interpreter startup. CRC validation is
// deliberately not repeated here (the engine validates the .sx once per NPU
// prefill); the tool only range-checks the two tensors it touches.
#include "sx/format.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {

constexpr int HIDDEN = 2048;
constexpr int SEQ = 512;
constexpr float EPS = 1e-6f;

using Clock = std::chrono::steady_clock;

const sx::Tensor* find_tensor(const sx::File& f, const std::string& name) {
    for (const auto& t : f.tensors) {
        if (name == t.name) return &t;
    }
    return nullptr;
}

float half_to_float(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, sizeof(v));
    return (float)v;
}

const sx::Tensor* require_tensor(const sx::File& f, const char* name) {
    const sx::Tensor* t = find_tensor(f, name);
    if (!t) throw std::runtime_error(std::string("missing tensor: ") + name);
    if (t->data_offset > f.size || t->data_size > f.size - t->data_offset) {
        throw std::runtime_error(std::string("tensor out of file range: ") + name);
    }
    if (t->scale_count > 0 &&
        (t->scale_offset > f.size || (uint64_t)t->scale_count * 2 > f.size - t->scale_offset)) {
        throw std::runtime_error(std::string("scales out of file range: ") + name);
    }
    return t;
}

// dot(int8 weights, float activations). The sum is a true float reduction, so
// -ffast-math is not needed: the vector paths keep four independent partial
// sums and reduce them at the end.
float dot_i8_f32(const int8_t* w, const float* y) {
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    int j = 0;
    for (; j + 63 < HIDDEN; j += 64) {
        __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j));
        __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j + 16));
        __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j + 32));
        __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j + 48));
        a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b0)),
                             _mm512_loadu_ps(y + j), a0);
        a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b1)),
                             _mm512_loadu_ps(y + j + 16), a1);
        a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b2)),
                             _mm512_loadu_ps(y + j + 32), a2);
        a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b3)),
                             _mm512_loadu_ps(y + j + 48), a3);
    }
    __m512 s = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    float acc = _mm512_reduce_add_ps(s);
    for (; j < HIDDEN; ++j) acc += (float)w[j] * y[j];
    return acc;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 31 < HIDDEN; j += 32) {
        __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + j));
        __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + j + 8));
        __m128i b2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + j + 16));
        __m128i b3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + j + 24));
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)),
                             _mm256_loadu_ps(y + j), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)),
                             _mm256_loadu_ps(y + j + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b2)),
                             _mm256_loadu_ps(y + j + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b3)),
                             _mm256_loadu_ps(y + j + 24), a3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 t = _mm_add_ps(lo, hi);
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
    float acc = _mm_cvtss_f32(t);
    for (; j < HIDDEN; ++j) acc += (float)w[j] * y[j];
    return acc;
#else
    float acc = 0.0f;
    for (int j = 0; j < HIDDEN; ++j) acc += (float)w[j] * y[j];
    return acc;
#endif
}

std::vector<int> top_k(const std::vector<float>& logits, int k) {
    std::vector<int> best((size_t)k, -1);
    for (int v = 0; v < (int)logits.size(); ++v) {
        const float lv = logits[(size_t)v];
        if (best[(size_t)k - 1] >= 0 && lv <= logits[(size_t)best[(size_t)k - 1]]) continue;
        size_t pos = (size_t)k - 1;
        while (pos > 0) {
            const int prev = best[pos - 1];
            if (prev >= 0 && lv <= logits[(size_t)prev]) break;
            best[pos] = best[pos - 1];
            --pos;
        }
        best[pos] = v;
    }
    return best;
}

long parse_long(const char* s, const char* what) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (!s[0] || !end || *end != '\0') {
        throw std::runtime_error(std::string("bad ") + what + ": " + s);
    }
    return v;
}

void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <model.sx> <hidden.bin> <row> [--topk N] [--logits out.bin]\n",
                 argv0);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        usage(argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string hidden_path = argv[2];
    long row = 0;
    int topk = 5;
    std::string logits_path;
    try {
        row = parse_long(argv[3], "row");
        for (int i = 4; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--topk" && i + 1 < argc) {
                topk = (int)parse_long(argv[++i], "topk");
            } else if (arg == "--logits" && i + 1 < argc) {
                logits_path = argv[++i];
            } else {
                std::fprintf(stderr, "sx-first-token: unknown argument: %s\n", arg.c_str());
                usage(argv[0]);
                return 2;
            }
        }
        if (topk < 1 || topk > 64) throw std::runtime_error("topk out of range 1..64");

        const auto t_load0 = Clock::now();
        sx::File f = sx::load(model_path);
        const sx::Tensor* norm = require_tensor(f, "model.norm.weight");
        const sx::Tensor* lm = require_tensor(f, "lm_head.weight");
        if (norm->dtype != (uint32_t)sx::DType::Float32 || norm->data_size != HIDDEN * sizeof(float)) {
            throw std::runtime_error("model.norm.weight is not f32[2048]");
        }
        if (lm->dtype != (uint32_t)sx::DType::Int8 || lm->rank != 2 ||
            lm->dims[1] != HIDDEN) {
            throw std::runtime_error("lm_head.weight is not int8[V][2048]");
        }
        const int vocab = (int)lm->dims[0];
        if (lm->scale_count != (uint32_t)vocab) {
            throw std::runtime_error("lm_head.weight scale_count != vocab");
        }

        std::vector<float> hidden((size_t)SEQ * HIDDEN);
        std::FILE* fi = std::fopen(hidden_path.c_str(), "rb");
        if (!fi) throw std::runtime_error("cannot open " + hidden_path);
        const size_t got = std::fread(hidden.data(), sizeof(float), hidden.size(), fi);
        std::fclose(fi);
        if (got != hidden.size()) {
            throw std::runtime_error("hidden.bin is not " + std::to_string(SEQ) +
                                     "x" + std::to_string(HIDDEN) + " f32");
        }
        const long nrows = SEQ;
        if (row < 0) row += nrows;
        if (row < 0 || row >= nrows) throw std::runtime_error("row out of range");
        const auto t_load1 = Clock::now();

        const auto t_comp0 = Clock::now();
        const float* x = hidden.data() + (size_t)row * HIDDEN;
        const float* gamma = reinterpret_cast<const float*>(f.base + norm->data_offset);
        double ss = 0.0;
        for (int j = 0; j < HIDDEN; ++j) ss += (double)x[j] * (double)x[j];
        const float inv = 1.0f / std::sqrt((float)(ss / HIDDEN) + EPS);
        std::vector<float> y((size_t)HIDDEN);
        for (int j = 0; j < HIDDEN; ++j) y[(size_t)j] = x[j] * inv * gamma[j];

        const int8_t* w = reinterpret_cast<const int8_t*>(f.base + lm->data_offset);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(f.base + lm->scale_offset);
        std::vector<float> logits((size_t)vocab);
        for (int v = 0; v < vocab; ++v) {
            const float s = dot_i8_f32(w + (size_t)v * HIDDEN, y.data());
            logits[(size_t)v] = s * half_to_float(scales[v]);
        }
        const std::vector<int> best = top_k(logits, topk);
        if (!logits_path.empty()) {
            std::FILE* fo = std::fopen(logits_path.c_str(), "wb");
            if (!fo) throw std::runtime_error("cannot open " + logits_path);
            const bool ok = std::fwrite(logits.data(), sizeof(float), logits.size(), fo) ==
                            logits.size();
            std::fclose(fo);
            if (!ok) throw std::runtime_error("short write " + logits_path);
        }
        const auto t_comp1 = Clock::now();

        std::printf("first_token %d\n", best[0]);
        std::printf("top");
        for (int id : best) std::printf(" %d", id);
        std::printf("\n");
        std::printf("timing load_s=%.3f compute_s=%.3f\n",
                    std::chrono::duration<double>(t_load1 - t_load0).count(),
                    std::chrono::duration<double>(t_comp1 - t_comp0).count());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sx-first-token: %s\n", e.what());
        return 1;
    }
}
