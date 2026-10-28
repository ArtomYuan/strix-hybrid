#ifndef SX_VEC_H
#define SX_VEC_H

// Vector kernels for the two hot host loops of sx-npu-all:
//
//   * activation quantisation: amax search, scale division, (int)lround and the
//     int16 -> three int8 limbs split;
//   * per-tile accumulation: the int32 limb sum, the per-token scale multiply
//     and the per-channel fp16 dequantisation.
//
// The scalar code in tools/sx-npu-all.cpp is the numerical reference and these
// kernels reproduce it bit for bit.  Four things need care:
//
//   * (int)std::lround(x) rounds halves away from zero, while cvtps_epi32 /
//     cvtpd_epi32 round halves to even.  The kernels build the lround result as
//     trunc(x + copysign(0.5, x)).  The addition is done in double, where it is
//     exact for every float with |x| <= 32768 (the activations are scaled to at
//     most 32767, and the float division can only push that to ~32767.002), so
//     the result is exactly the half-away-from-zero rounded integer; the
//     truncation towards zero is cvttpd_epi32.
//
//   * The limb accumulator is int32, not int64.  A tile has K = 512, the
//     activations are |a16| <= 32767 and the int8 weights are |w| <= 128, so
//     |sum_k w*a16| <= 512 * 128 * 32767 = 2147418112 < INT32_MAX, and the two
//     partial sums (C0 + 64*C1 and that plus 4096*C2) are bounded by the same
//     number because the limbs reconstruct exactly a16.  The 64x and 4096x
//     terms themselves are <= 2^31 as well (|C1| <= 512*128*63, |C2| <=
//     512*128*7), so every int32 add in the fused kernel is exact and equals
//     the int64 limb sum of the scalar reference.
//
//   * acc is int64 by default.  The faster int32 accumulator is only used when
//     the caller proves |acc| < INT32_MAX for the tile: with |total| bounded by
//     512*128*32767, |sum of kt v| is bounded by kt * 512*128*32767 * max_scale,
//     so kt * max_scale < 1 is a sound guard.  The caller (sx-npu-all) checks
//     that guard per tile and falls back to the int64 kernel otherwise.
//
//   * (int64_t)(double)v truncates towards zero.  cvttpd_epi64 has exactly
//     those semantics; the AVX2 path has no 64-bit double conversion, so it
//     converts int64 -> double from the 32-bit halves (exact below 2^53),
//     multiplies in double, and uses cvttpd_epi32 only when the product is
//     known to fit in int32; otherwise a scalar fallback keeps the semantics.
//
// FP division and multiplication are IEEE operations, so div_ps/mul_pd
// reproduce them; no reassociation, no FMA, no -ffast-math is introduced.  The
// only order changes are over exact integer sums and over max/fabs reductions
// that are order independent for finite values.
//
// Build selection:
//   default                AVX2 when the compiler targets it, else scalar
//   -DSX_VEC_WANT_AVX512   also compile the AVX-512 kernels (opt-in)
//   -DSX_VEC_SCALAR        scalar reference (differential-test build)
//   -DSX_VEC_NO_AVX2       scalar reference (same as SX_VEC_SCALAR)
//
// AVX-512 is opt-in because it measured slower end to end on host-b (Zen 5 /
// Radeon 8060S): its quant kernels are ~2x faster, but the 512-bit code costs
// the rest of the process clock, so npu_ms and the process wall both rise.  The
// interleaved A/B numbers are in docs/devlog/2026-10-29-vector-acc-quant.md.
//
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(SX_VEC_SCALAR) || defined(SX_VEC_NO_AVX2)
# define SX_VEC_USE_AVX512 0
# define SX_VEC_USE_AVX2 0
#else
# if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__) && \
     defined(__AVX512VL__) && defined(SX_VEC_WANT_AVX512)
#  define SX_VEC_USE_AVX512 1
# else
#  define SX_VEC_USE_AVX512 0
# endif
# if defined(__AVX2__) && defined(__F16C__)
#  define SX_VEC_USE_AVX2 1
# else
#  define SX_VEC_USE_AVX2 0
# endif
#endif

namespace sxvec {

// IEEE binary16 -> binary32, identical to the _Float16 conversion used by the
// scalar reference (every half value is exactly representable in float).
inline float half_to_float(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, sizeof(v));
    return (float)v;
}

// std::max(amax, 1e-12f) / 32767.0f, evaluated exactly like the scalar code.
inline float scale_from_amax(float amax) {
    return std::max(amax, 1e-12f) / 32767.0f;
}

// ---------------------------------------------------------------------------
// Scalar reference implementations (also the portable fallback)
// ---------------------------------------------------------------------------

inline float amax_scalar(const float* src, int n) {
    float a = 0.0f;
    for (int i = 0; i < n; ++i) a = std::max(a, std::fabs(src[i]));
    return a;
}

inline void quant_limbs_scalar(const float* src, int n, float* scale_out,
                               int8_t* l0, int8_t* l1, int8_t* l2) {
    const float sc = scale_from_amax(amax_scalar(src, n));
    *scale_out = sc;
    for (int i = 0; i < n; ++i) {
        int v = (int)std::lround(src[i] / sc);
        int a0 = v % 64; v /= 64;
        int a1 = v % 64; v /= 64;
        int a2 = v;
        l0[i] = (int8_t)a0;
        l1[i] = (int8_t)a1;
        l2[i] = (int8_t)a2;
    }
}

inline void quant_i16_scalar(const float* src, int n, float* scale_out,
                             int16_t* out) {
    const float sc = scale_from_amax(amax_scalar(src, n));
    *scale_out = sc;
    for (int i = 0; i < n; ++i)
        out[i] = (int16_t)std::lround(src[i] / sc);
}

inline void split_i16_limbs_scalar(const int16_t* q, int n, int8_t* l0,
                                   int8_t* l1, int8_t* l2) {
    for (int i = 0; i < n; ++i) {
        int v = q[i];
        int a0 = v % 64; v /= 64;
        int a1 = v % 64; v /= 64;
        int a2 = v;
        l0[i] = (int8_t)a0;
        l1[i] = (int8_t)a1;
        l2[i] = (int8_t)a2;
    }
}

// One tile: total = c0[i] + (c1[i] << 6) + (c2[i] << 12), then
//   v     = (int64_t)((double)total * scale)
//   acc[i] = first ? v : acc[i] + v
//   out[i] = (float)acc[i] * half_to_float(ws[i])      (only when out != null)
inline void acc_fuse012_scalar(int64_t* acc, const int32_t* c0, const int32_t* c1,
                               const int32_t* c2, int n, double scale, bool first,
                               float* out, const uint16_t* ws) {
    for (int i = 0; i < n; ++i) {
        const int32_t total = c0[i] + (c1[i] << 6) + (c2[i] << 12);
        const int64_t v = (int64_t)((double)total * scale);
        const int64_t a = first ? v : acc[i] + v;
        // out is only set for the last kt, after which acc is dead.
        if (out) out[i] = (float)a * half_to_float(ws[i]);
        else acc[i] = a;
    }
}

// int32 accumulator variant of acc_fuse012; the caller must guarantee that
// |c0 + 64*c1 + 4096*c2| * |scale| < INT32_MAX and that the accumulated sum
// stays below INT32_MAX (the guard documented at the top of this file).
inline void acc_fuse012_i32_scalar(int32_t* acc, const int32_t* c0,
                                   const int32_t* c1, const int32_t* c2, int n,
                                   double scale, bool first, float* out,
                                   const uint16_t* ws) {
    for (int i = 0; i < n; ++i) {
        const int32_t total = c0[i] + (c1[i] << 6) + (c2[i] << 12);
        const int32_t v = (int32_t)((double)total * scale);
        const int32_t a = first ? v : acc[i] + v;
        if (out) out[i] = (float)a * half_to_float(ws[i]);
        else acc[i] = a;
    }
}

#if SX_VEC_USE_AVX512
// ---------------------------------------------------------------------------
// AVX-512 (Zen 5: F/DQ/BW/VL, no downclocking on this part)
// ---------------------------------------------------------------------------

inline float amax_avx512(const float* src, int n) {
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    __m512 m = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(src + i);
        const __m512 ax = _mm512_and_ps(x, absmask);
        // std::max keeps the accumulator when the value is NaN; mask the max so
        // a NaN lane cannot replace the accumulator.
        const __mmask16 ord = _mm512_cmp_ps_mask(ax, ax, _CMP_ORD_Q);
        m = _mm512_mask_max_ps(m, ord, m, ax);
    }
    float a = _mm512_reduce_max_ps(m);
    for (; i < n; ++i) a = std::max(a, std::fabs(src[i]));
    return a;
}

inline void quant_limbs_avx512(const float* src, int n, float* scale_out,
                               int8_t* l0, int8_t* l1, int8_t* l2) {
    const float sc = scale_from_amax(amax_avx512(src, n));
    *scale_out = sc;
    const __m512 scv = _mm512_set1_ps(sc);
    const __m512d negzero = _mm512_set1_pd(-0.0);  // sign-bit mask
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512i m63 = _mm512_set1_epi32(63);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(src + i);
        const __m512 y = _mm512_div_ps(x, scv);
        // lround(y) = trunc(y + copysign(0.5, y)), the add done in double.
        const __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(y));
        const __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(y, 1));
        const __m512d t0 = _mm512_add_pd(d0, _mm512_or_pd(_mm512_and_pd(d0, negzero), half));
        const __m512d t1 = _mm512_add_pd(d1, _mm512_or_pd(_mm512_and_pd(d1, negzero), half));
        const __m256i lo = _mm512_cvttpd_epi32(t0);
        const __m256i hi = _mm512_cvttpd_epi32(t1);
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        // C truncating division by 64: (v + ((v>>31) & 63)) >> 6.
        const __m512i s = _mm512_srai_epi32(v, 31);
        const __m512i q0 = _mm512_srai_epi32(
            _mm512_add_epi32(v, _mm512_and_si512(s, m63)), 6);
        const __m512i a0 = _mm512_sub_epi32(v, _mm512_slli_epi32(q0, 6));
        const __m512i s1 = _mm512_srai_epi32(q0, 31);
        const __m512i q1 = _mm512_srai_epi32(
            _mm512_add_epi32(q0, _mm512_and_si512(s1, m63)), 6);
        const __m512i a1 = _mm512_sub_epi32(q0, _mm512_slli_epi32(q1, 6));
        const __m512i a2 = q1;
        _mm_storeu_si128((__m128i*)(l0 + i), _mm512_cvtepi32_epi8(a0));
        _mm_storeu_si128((__m128i*)(l1 + i), _mm512_cvtepi32_epi8(a1));
        _mm_storeu_si128((__m128i*)(l2 + i), _mm512_cvtepi32_epi8(a2));
    }
    for (; i < n; ++i) {
        int v = (int)std::lround(src[i] / sc);
        int a0 = v % 64; v /= 64;
        int a1 = v % 64; v /= 64;
        l0[i] = (int8_t)a0;
        l1[i] = (int8_t)a1;
        l2[i] = (int8_t)v;
    }
}

inline void quant_i16_avx512(const float* src, int n, float* scale_out,
                             int16_t* out) {
    const float sc = scale_from_amax(amax_avx512(src, n));
    *scale_out = sc;
    const __m512 scv = _mm512_set1_ps(sc);
    const __m512d negzero = _mm512_set1_pd(-0.0);
    const __m512d half = _mm512_set1_pd(0.5);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(src + i);
        const __m512 y = _mm512_div_ps(x, scv);
        const __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(y));
        const __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(y, 1));
        const __m512d t0 = _mm512_add_pd(d0, _mm512_or_pd(_mm512_and_pd(d0, negzero), half));
        const __m512d t1 = _mm512_add_pd(d1, _mm512_or_pd(_mm512_and_pd(d1, negzero), half));
        const __m256i lo = _mm512_cvttpd_epi32(t0);
        const __m256i hi = _mm512_cvttpd_epi32(t1);
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        // VPMOVDW keeps the low 16 bits, exactly the (int16_t) cast.
        _mm256_storeu_si256((__m256i*)(out + i), _mm512_cvtepi32_epi16(v));
    }
    for (; i < n; ++i) out[i] = (int16_t)std::lround(src[i] / sc);
}

inline void split_i16_limbs_avx512(const int16_t* q, int n, int8_t* l0,
                                   int8_t* l1, int8_t* l2) {
    const __m512i m63 = _mm512_set1_epi32(63);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i w = _mm256_loadu_si256((const __m256i*)(q + i));
        const __m512i v = _mm512_cvtepi16_epi32(w);
        const __m512i s = _mm512_srai_epi32(v, 31);
        const __m512i q0 = _mm512_srai_epi32(
            _mm512_add_epi32(v, _mm512_and_si512(s, m63)), 6);
        const __m512i a0 = _mm512_sub_epi32(v, _mm512_slli_epi32(q0, 6));
        const __m512i s1 = _mm512_srai_epi32(q0, 31);
        const __m512i q1 = _mm512_srai_epi32(
            _mm512_add_epi32(q0, _mm512_and_si512(s1, m63)), 6);
        const __m512i a1 = _mm512_sub_epi32(q0, _mm512_slli_epi32(q1, 6));
        const __m512i a2 = q1;
        _mm_storeu_si128((__m128i*)(l0 + i), _mm512_cvtepi32_epi8(a0));
        _mm_storeu_si128((__m128i*)(l1 + i), _mm512_cvtepi32_epi8(a1));
        _mm_storeu_si128((__m128i*)(l2 + i), _mm512_cvtepi32_epi8(a2));
    }
    for (; i < n; ++i) {
        int v = q[i];
        int a0 = v % 64; v /= 64;
        int a1 = v % 64; v /= 64;
        l0[i] = (int8_t)a0;
        l1[i] = (int8_t)a1;
        l2[i] = (int8_t)v;
    }
}

// Scale eight int32 totals into int64, accumulate and dequantise.
inline void finalize8_avx512(int64_t* acc, __m256i total, double scale, bool first,
                             float* out, const uint16_t* ws) {
    const __m512d d = _mm512_cvtepi32_pd(total);
    const __m512i v = _mm512_cvttpd_epi64(
        _mm512_mul_pd(d, _mm512_set1_pd(scale)));
    const __m512i r = first ? v
                            : _mm512_add_epi64(_mm512_loadu_si512((const void*)acc), v);
    if (!out) {
        _mm512_storeu_si512((void*)acc, r);
    } else {
        const __m256 f = _mm512_cvtepi64_ps(r);
        const __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)ws));
        _mm256_storeu_ps(out, _mm256_mul_ps(f, wf));
    }
}

// 8 int32 lanes: the 8-lane tail of the 16-wide kernel.
inline void finalize8_i32_avx512(int32_t* acc, __m256i total, double scale,
                                 bool first, float* out, const uint16_t* ws) {
    const __m512d d = _mm512_cvtepi32_pd(total);
    const __m256i v = _mm512_cvttpd_epi32(_mm512_mul_pd(d, _mm512_set1_pd(scale)));
    const __m256i r = first ? v
                            : _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)acc), v);
    if (!out) {
        _mm256_storeu_si256((__m256i*)acc, r);
    } else {
        const __m256 f = _mm256_cvtepi32_ps(r);
        const __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)ws));
        _mm256_storeu_ps(out, _mm256_mul_ps(f, wf));
    }
}

// 16 int32 lanes: combine, scale, truncate, accumulate, optionally dequantise.
inline void finalize16_i32_avx512(int32_t* acc, __m512i total, double scale,
                                  bool first, float* out, const uint16_t* ws) {
    const __m512d sv = _mm512_set1_pd(scale);
    const __m256i v0 = _mm512_cvttpd_epi32(
        _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(total)), sv));
    const __m256i v1 = _mm512_cvttpd_epi32(_mm512_mul_pd(
        _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(total, 1)), sv));
    const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
    const __m512i r = first ? v
                            : _mm512_add_epi32(_mm512_loadu_si512((const void*)acc), v);
    // out is only set for the last kt, after which acc is dead: the store is
    // skipped then and the dequantised row is written instead.
    if (!out) {
        _mm512_storeu_si512((void*)acc, r);
    } else {
        const __m512 f = _mm512_cvtepi32_ps(r);
        const __m512 wf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)ws));
        _mm512_storeu_ps(out, _mm512_mul_ps(f, wf));
    }
}

inline void acc_fuse012_i32_avx512(int32_t* acc, const int32_t* c0,
                                   const int32_t* c1, const int32_t* c2, int n,
                                   double scale, bool first, float* out,
                                   const uint16_t* ws) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i a = _mm512_loadu_si512((const void*)(c0 + i));
        const __m512i b = _mm512_loadu_si512((const void*)(c1 + i));
        const __m512i c = _mm512_loadu_si512((const void*)(c2 + i));
        const __m512i total = _mm512_add_epi32(
            _mm512_add_epi32(a, _mm512_slli_epi32(b, 6)), _mm512_slli_epi32(c, 12));
        finalize16_i32_avx512(acc + i, total, scale, first,
                              out ? out + i : nullptr, out ? ws + i : nullptr);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i a = _mm256_loadu_si256((const __m256i*)(c0 + i));
        const __m256i b = _mm256_loadu_si256((const __m256i*)(c1 + i));
        const __m256i c = _mm256_loadu_si256((const __m256i*)(c2 + i));
        const __m256i total = _mm256_add_epi32(
            _mm256_add_epi32(a, _mm256_slli_epi32(b, 6)), _mm256_slli_epi32(c, 12));
        finalize8_i32_avx512(acc + i, total, scale, first,
                             out ? out + i : nullptr, out ? ws + i : nullptr);
    }
    for (; i < n; ++i) {
        const int32_t total = c0[i] + (c1[i] << 6) + (c2[i] << 12);
        const int32_t v = (int32_t)((double)total * scale);
        const int32_t a = first ? v : acc[i] + v;
        if (out) out[i] = (float)a * half_to_float(ws[i]);
        else acc[i] = a;
    }
}

inline void acc_fuse012_avx512(int64_t* acc, const int32_t* c0, const int32_t* c1,
                               const int32_t* c2, int n, double scale, bool first,
                               float* out, const uint16_t* ws) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i a = _mm256_loadu_si256((const __m256i*)(c0 + i));
        const __m256i b = _mm256_loadu_si256((const __m256i*)(c1 + i));
        const __m256i c = _mm256_loadu_si256((const __m256i*)(c2 + i));
        const __m256i total = _mm256_add_epi32(
            _mm256_add_epi32(a, _mm256_slli_epi32(b, 6)), _mm256_slli_epi32(c, 12));
        finalize8_avx512(acc + i, total, scale, first,
                         out ? out + i : nullptr, out ? ws + i : nullptr);
    }
    for (; i < n; ++i) {
        const int32_t total = c0[i] + (c1[i] << 6) + (c2[i] << 12);
        const int64_t v = (int64_t)((double)total * scale);
        const int64_t a = first ? v : acc[i] + v;
        if (out) out[i] = (float)a * half_to_float(ws[i]);
        else acc[i] = a;
    }
}

#endif  // SX_VEC_USE_AVX512

#if SX_VEC_USE_AVX2
// ---------------------------------------------------------------------------
// AVX2 (baseline path)
// ---------------------------------------------------------------------------

inline float amax_avx2(const float* src, int n) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 m = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(src + i);
        const __m256 ax = _mm256_and_ps(x, absmask);
        const __m256 ord = _mm256_cmp_ps(ax, ax, _CMP_ORD_Q);
        m = _mm256_blendv_ps(m, _mm256_max_ps(m, ax), ord);
    }
    // horizontal max: no requirement on order (finite values)
    __m128 lo = _mm256_castps256_ps128(m);
    __m128 hi = _mm256_extractf128_ps(m, 1);
    __m128 mm = _mm_max_ps(lo, hi);
    mm = _mm_max_ps(mm, _mm_movehl_ps(mm, mm));
    mm = _mm_max_ss(mm, _mm_shuffle_ps(mm, mm, 0x55));
    float a = _mm_cvtss_f32(mm);
    for (; i < n; ++i) a = std::max(a, std::fabs(src[i]));
    return a;
}

// lround of four floats: trunc(x + copysign(0.5, x)) with the add in double.
inline __m128i lround4_avx2(__m128 x) {
    const __m256d negzero = _mm256_set1_pd(-0.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d d = _mm256_cvtps_pd(x);
    const __m256d t = _mm256_add_pd(d, _mm256_or_pd(_mm256_and_pd(d, negzero), half));
    return _mm256_cvttpd_epi32(t);
}

// Store the low byte of eight int32 lanes to eight consecutive int8 bytes.
inline void store8_i8_avx2(int8_t* dst, __m256i v) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        0, 4, 8, 12, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m256i b = _mm256_shuffle_epi8(v, shuf);
    const __m128i lo = _mm256_castsi256_si128(b);
    const __m128i hi = _mm256_extracti128_si256(b, 1);
    _mm_storel_epi64((__m128i*)dst, _mm_unpacklo_epi32(lo, hi));
}

inline void store8_i16_avx2(int16_t* dst, __m256i v) {
    // Values are within int16 range, so the saturating pack is an exact cast.
    const __m256i p = _mm256_packs_epi32(v, v);
    const __m128i lo = _mm256_castsi256_si128(p);       // e0..e3, e0..e3
    const __m128i hi = _mm256_extracti128_si256(p, 1);  // e4..e7, e4..e7
    _mm_storeu_si128((__m128i*)dst, _mm_unpacklo_epi64(lo, hi));
}

inline void split_limbs8_avx2(__m256i v, int8_t* l0, int8_t* l1, int8_t* l2) {
    const __m256i m63 = _mm256_set1_epi32(63);
    const __m256i s = _mm256_srai_epi32(v, 31);
    const __m256i q0 = _mm256_srai_epi32(
        _mm256_add_epi32(v, _mm256_and_si256(s, m63)), 6);
    const __m256i a0 = _mm256_sub_epi32(v, _mm256_slli_epi32(q0, 6));
    const __m256i s1 = _mm256_srai_epi32(q0, 31);
    const __m256i q1 = _mm256_srai_epi32(
        _mm256_add_epi32(q0, _mm256_and_si256(s1, m63)), 6);
    const __m256i a1 = _mm256_sub_epi32(q0, _mm256_slli_epi32(q1, 6));
    store8_i8_avx2(l0, a0);
    store8_i8_avx2(l1, a1);
    store8_i8_avx2(l2, q1);
}

inline void quant_limbs_avx2(const float* src, int n, float* scale_out,
                             int8_t* l0, int8_t* l1, int8_t* l2) {
    const float sc = scale_from_amax(amax_avx2(src, n));
    *scale_out = sc;
    const __m256 scv = _mm256_set1_ps(sc);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 y = _mm256_div_ps(_mm256_loadu_ps(src + i), scv);
        const __m128i vlo = lround4_avx2(_mm256_castps256_ps128(y));
        const __m128i vhi = lround4_avx2(_mm256_extractf128_ps(y, 1));
        const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(vlo), vhi, 1);
        split_limbs8_avx2(v, l0 + i, l1 + i, l2 + i);
    }
    for (; i < n; ++i) {
        int v = (int)std::lround(src[i] / sc);
        int a0 = v % 64; v /= 64;
        int a1 = v % 64; v /= 64;
        l0[i] = (int8_t)a0;
        l1[i] = (int8_t)a1;
        l2[i] = (int8_t)v;
    }
}

inline void quant_i16_avx2(const float* src, int n, float* scale_out,
                           int16_t* out) {
    const float sc = scale_from_amax(amax_avx2(src, n));
    *scale_out = sc;
    const __m256 scv = _mm256_set1_ps(sc);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 y = _mm256_div_ps(_mm256_loadu_ps(src + i), scv);
        const __m128i vlo = lround4_avx2(_mm256_castps256_ps128(y));
        const __m128i vhi = lround4_avx2(_mm256_extractf128_ps(y, 1));
        const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(vlo), vhi, 1);
        store8_i16_avx2(out + i, v);
    }
    for (; i < n; ++i) out[i] = (int16_t)std::lround(src[i] / sc);
}

inline void split_i16_limbs_avx2(const int16_t* q, int n, int8_t* l0,
                                 int8_t* l1, int8_t* l2) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_cvtepi16_epi32(
            _mm_loadu_si128((const __m128i*)(q + i)));
        split_limbs8_avx2(v, l0 + i, l1 + i, l2 + i);
    }
    for (; i < n; ++i) {
        int v = q[i];
        int a0 = v % 64; v /= 64;
        int a1 = v % 64; v /= 64;
        l0[i] = (int8_t)a0;
        l1[i] = (int8_t)a1;
        l2[i] = (int8_t)v;
    }
}

// Exact conversion of four int64 lanes to double, valid for |v| < 2^53.
// The value is rebuilt from the signed high half and the unsigned low half:
// v = hi * 2^32 + lo, and both terms are exact in double.
inline __m256d i64_to_pd_avx2(__m256i v) {
    const __m256i lo_sh = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128i lo_l = _mm256_castsi256_si128(lo_sh);
    const __m128i lo_h = _mm256_extracti128_si256(lo_sh, 1);
    const __m128i lo32 = _mm_unpacklo_epi64(lo_l, lo_h);  // d0, d2, d4, d6
    const __m128i even = _mm_srli_epi32(lo32, 1);
    const __m128i odd = _mm_and_si128(lo32, _mm_set1_epi32(1));
    const __m256d lo_d = _mm256_add_pd(
        _mm256_mul_pd(_mm256_cvtepi32_pd(even), _mm256_set1_pd(2.0)),
        _mm256_cvtepi32_pd(odd));

    const __m256i hi_sh = _mm256_shuffle_epi32(v, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128i hi_l = _mm256_castsi256_si128(hi_sh);
    const __m128i hi_h = _mm256_extracti128_si256(hi_sh, 1);
    const __m128i hi32 = _mm_unpacklo_epi64(hi_l, hi_h);  // d1, d3, d5, d7
    const __m256d hi_d = _mm256_cvtepi32_pd(hi32);

    return _mm256_add_pd(_mm256_mul_pd(hi_d, _mm256_set1_pd(4294967296.0)), lo_d);
}

// True when all four lanes satisfy |v| < 2^53: then the double rebuild is
// exact and the double->float cast rounds only once, like the scalar code.
inline bool i64_in_pd_range_avx2(__m256i v) {
    const __m256i hi_sh = _mm256_shuffle_epi32(v, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128i hi_l = _mm256_castsi256_si128(hi_sh);
    const __m128i hi_h = _mm256_extracti128_si256(hi_sh, 1);
    const __m128i hi32 = _mm_unpacklo_epi64(hi_l, hi_h);  // floor(v / 2^32)
    const __m128i lim = _mm_set1_epi32((1 << 21) - 1);
    const __m128i neglim = _mm_set1_epi32(1 << 21);
    const __m128i gt = _mm_cmpgt_epi32(hi32, lim);
    const __m128i lt = _mm_cmpgt_epi32(_mm_sub_epi32(_mm_setzero_si128(), neglim), hi32);
    return _mm_movemask_epi8(_mm_or_si128(gt, lt)) == 0;
}

// Truncate four doubles towards zero into int64 lanes; false when a lane does
// not fit in int32 (the caller then takes the scalar path for those lanes).
inline bool pd_to_i64_trunc_avx2(__m256d t, __m256i* out) {
    const __m256d abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), t);
    if (_mm256_movemask_pd(_mm256_cmp_pd(abs, _mm256_set1_pd(2147483648.0),
                                         _CMP_GE_OQ)))
        return false;
    *out = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(t));
    return true;
}

// Scale four int32 totals into int64, accumulate and dequantise.
inline void finalize4_avx2(int64_t* acc, __m128i total, double scale, bool first,
                           float* out, const uint16_t* ws) {
    const __m256d d = _mm256_cvtepi32_pd(total);
    __m256i v;
    if (!pd_to_i64_trunc_avx2(_mm256_mul_pd(d, _mm256_set1_pd(scale)), &v)) {
        int32_t t4[4];
        _mm_storeu_si128((__m128i*)t4, total);
        for (int j = 0; j < 4; ++j) {
            const int64_t vv = (int64_t)((double)t4[j] * scale);
            const int64_t a = first ? vv : acc[j] + vv;
            if (out) out[j] = (float)a * half_to_float(ws[j]);
            else acc[j] = a;
        }
        return;
    }
    const __m256i r = first ? v
                            : _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)acc), v);
    if (!out) {
        _mm256_storeu_si256((__m256i*)acc, r);
    } else if (!i64_in_pd_range_avx2(r)) {
        // |acc| >= 2^53: the double rebuild would round twice before the float
        // conversion, so cast the int64 straight to float like the scalar code.
        int64_t r4[4];
        _mm256_storeu_si256((__m256i*)r4, r);
        for (int j = 0; j < 4; ++j) out[j] = (float)r4[j] * half_to_float(ws[j]);
    } else {
        const __m128 f = _mm256_cvtpd_ps(i64_to_pd_avx2(r));
        const __m128 wf = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)ws));
        _mm_storeu_ps(out, _mm_mul_ps(f, wf));
    }
}

inline void finalize4_i32_avx2(int32_t* acc, __m128i total, double scale,
                               bool first, float* out, const uint16_t* ws) {
    const __m256d d = _mm256_cvtepi32_pd(total);
    const __m128i v = _mm256_cvttpd_epi32(_mm256_mul_pd(d, _mm256_set1_pd(scale)));
    const __m128i r = first ? v
                            : _mm_add_epi32(_mm_loadu_si128((const __m128i*)acc), v);
    if (!out) {
        _mm_storeu_si128((__m128i*)acc, r);
    } else {
        const __m128 f = _mm_cvtepi32_ps(r);
        const __m128 wf = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)ws));
        _mm_storeu_ps(out, _mm_mul_ps(f, wf));
    }
}

inline void acc_fuse012_i32_avx2(int32_t* acc, const int32_t* c0,
                                 const int32_t* c1, const int32_t* c2, int n,
                                 double scale, bool first, float* out,
                                 const uint16_t* ws) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128i a = _mm_loadu_si128((const __m128i*)(c0 + i));
        const __m128i b = _mm_loadu_si128((const __m128i*)(c1 + i));
        const __m128i c = _mm_loadu_si128((const __m128i*)(c2 + i));
        const __m128i total = _mm_add_epi32(
            _mm_add_epi32(a, _mm_slli_epi32(b, 6)), _mm_slli_epi32(c, 12));
        finalize4_i32_avx2(acc + i, total, scale, first,
                           out ? out + i : nullptr, out ? ws + i : nullptr);
    }
    for (; i < n; ++i) {
        const int32_t total = c0[i] + (c1[i] << 6) + (c2[i] << 12);
        const int32_t v = (int32_t)((double)total * scale);
        const int32_t a = first ? v : acc[i] + v;
        if (out) out[i] = (float)a * half_to_float(ws[i]);
        else acc[i] = a;
    }
}

inline void acc_fuse012_avx2(int64_t* acc, const int32_t* c0, const int32_t* c1,
                             const int32_t* c2, int n, double scale, bool first,
                             float* out, const uint16_t* ws) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128i a = _mm_loadu_si128((const __m128i*)(c0 + i));
        const __m128i b = _mm_loadu_si128((const __m128i*)(c1 + i));
        const __m128i c = _mm_loadu_si128((const __m128i*)(c2 + i));
        const __m128i total = _mm_add_epi32(
            _mm_add_epi32(a, _mm_slli_epi32(b, 6)), _mm_slli_epi32(c, 12));
        finalize4_avx2(acc + i, total, scale, first,
                       out ? out + i : nullptr, out ? ws + i : nullptr);
    }
    for (; i < n; ++i) {
        const int32_t total = c0[i] + (c1[i] << 6) + (c2[i] << 12);
        const int64_t v = (int64_t)((double)total * scale);
        const int64_t a = first ? v : acc[i] + v;
        if (out) out[i] = (float)a * half_to_float(ws[i]);
        else acc[i] = a;
    }
}

#endif  // SX_VEC_USE_AVX2

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

inline float amax(const float* src, int n) {
#if SX_VEC_USE_AVX512
    return amax_avx512(src, n);
#elif SX_VEC_USE_AVX2
    return amax_avx2(src, n);
#else
    return amax_scalar(src, n);
#endif
}

inline void quant_limbs(const float* src, int n, float* scale_out,
                        int8_t* l0, int8_t* l1, int8_t* l2) {
#if SX_VEC_USE_AVX512
    quant_limbs_avx512(src, n, scale_out, l0, l1, l2);
#elif SX_VEC_USE_AVX2
    quant_limbs_avx2(src, n, scale_out, l0, l1, l2);
#else
    quant_limbs_scalar(src, n, scale_out, l0, l1, l2);
#endif
}

inline void quant_i16(const float* src, int n, float* scale_out, int16_t* out) {
#if SX_VEC_USE_AVX512
    quant_i16_avx512(src, n, scale_out, out);
#elif SX_VEC_USE_AVX2
    quant_i16_avx2(src, n, scale_out, out);
#else
    quant_i16_scalar(src, n, scale_out, out);
#endif
}

inline void split_i16_limbs(const int16_t* q, int n, int8_t* l0, int8_t* l1,
                            int8_t* l2) {
#if SX_VEC_USE_AVX512
    split_i16_limbs_avx512(q, n, l0, l1, l2);
#elif SX_VEC_USE_AVX2
    split_i16_limbs_avx2(q, n, l0, l1, l2);
#else
    split_i16_limbs_scalar(q, n, l0, l1, l2);
#endif
}

inline void acc_fuse012_i32(int32_t* acc, const int32_t* c0, const int32_t* c1,
                             const int32_t* c2, int n, double scale, bool first,
                             float* out, const uint16_t* ws) {
#if SX_VEC_USE_AVX512
    acc_fuse012_i32_avx512(acc, c0, c1, c2, n, scale, first, out, ws);
#elif SX_VEC_USE_AVX2
    acc_fuse012_i32_avx2(acc, c0, c1, c2, n, scale, first, out, ws);
#else
    acc_fuse012_i32_scalar(acc, c0, c1, c2, n, scale, first, out, ws);
#endif
}

inline void acc_fuse012(int64_t* acc, const int32_t* c0, const int32_t* c1,
                        const int32_t* c2, int n, double scale, bool first,
                        float* out, const uint16_t* ws) {
#if SX_VEC_USE_AVX512
    acc_fuse012_avx512(acc, c0, c1, c2, n, scale, first, out, ws);
#elif SX_VEC_USE_AVX2
    acc_fuse012_avx2(acc, c0, c1, c2, n, scale, first, out, ws);
#else
    acc_fuse012_scalar(acc, c0, c1, c2, n, scale, first, out, ws);
#endif
}

}  // namespace sxvec

#endif  // SX_VEC_H
