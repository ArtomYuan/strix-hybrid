#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>

// Original per-(token, head) kernel. Kept as the fallback for shapes the tiled
// kernel does not cover (qh != 2*kvh, hd != 128, tokens not a multiple of 4).
// Per key it does one serial hd-dot, then a 128-thread max/sum tree; the AV
// phase accumulates keys in ascending order. The tiled kernel below reproduces
// exactly this arithmetic order per (token, head) unit, so outputs are
// bit-identical.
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

// Exact query-tiled kernel: one block per (kv head, TQ-token tile). The two q
// heads that share the kv head are computed in the same block, and the tile's
// TQ tokens are processed together, so a K/V row is read once for up to
// 2*TQ units instead of once per (token, head) block. Thread u*128+tid belongs
// to unit u = token_in_tile*2 + q_head_parity; within a unit the arithmetic is
// the same as attn_kernel (key stride 128, same serial dot, same 128-thread
// max/sum tree, same ascending AV loop), so every output float is bit-identical.
template <int TQ>
__global__ void attn_tiled_kernel(const float* __restrict__ q,
                                  const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  float* __restrict__ out,
                                  int tokens, int qh, int kvh, int hd) {
    const int kh = blockIdx.x;
    const int t0 = blockIdx.y * TQ;
    const int tid = threadIdx.x & 127;
    const int u = threadIdx.x >> 7;
    const int j = u >> 1;
    const int par = u & 1;
    const int t = t0 + j;
    const int h = 2 * kh + par;

    extern __shared__ float s[];          // TQ*2 rows of `tokens` floats
    __shared__ float red[TQ * 2 * 128];
    float* su = s + (size_t)u * tokens;

    const float* qp = q + ((size_t)t * qh + h) * hd;
    const float scale = 1.0f / sqrtf((float)hd);

    float lmax = -1e30f;
    for (int key = tid; key <= t; key += 128) {
        const float* kp = k + ((size_t)key * kvh + kh) * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
        su[key] = dot * scale;
        lmax = fmaxf(lmax, su[key]);
    }
    float* r = red + (size_t)u * 128;
    r[tid] = lmax;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) r[tid] = fmaxf(r[tid], r[tid + stride]);
        __syncthreads();
    }
    const float m = r[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int key = tid; key <= t; key += 128) {
        su[key] = expf(su[key] - m);
        lsum += su[key];
    }
    r[tid] = lsum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) r[tid] += r[tid + stride];
        __syncthreads();
    }
    const float inv = 1.0f / r[0];

    float acc = 0.0f;
    for (int key = 0; key <= t; ++key) {
        acc += su[key] * v[((size_t)key * kvh + kh) * hd + tid];
    }
    out[((size_t)t * qh + h) * hd + tid] = acc * inv;
}

extern "C" int attention_gpu(const float* q, const float* k, const float* v,
                             float* out, int tokens, int qh, int kvh, int hd) {
    // Persistent device scratch: allocated once per shape instead of
    // 4x hipMalloc + 4x hipFree per layer (measured 0.68 of 0.83 ms/call).
    static float* dq = nullptr;
    static float* dk = nullptr;
    static float* dv = nullptr;
    static float* dout = nullptr;
    static size_t cap_q = 0;
    static size_t cap_k = 0;

    const size_t nq = (size_t)tokens * qh * hd;
    const size_t nk = (size_t)tokens * kvh * hd;
    if (dq == nullptr || cap_q != nq) {
        if (dq != nullptr) { (void)hipFree(dq); (void)hipFree(dout); }
        if (hipMalloc(&dq, nq * sizeof(float)) != hipSuccess) return 1;
        if (hipMalloc(&dout, nq * sizeof(float)) != hipSuccess) return 4;
        cap_q = nq;
    }
    if (dk == nullptr || cap_k != nk) {
        if (dk != nullptr) { (void)hipFree(dk); (void)hipFree(dv); }
        if (hipMalloc(&dk, nk * sizeof(float)) != hipSuccess) return 2;
        if (hipMalloc(&dv, nk * sizeof(float)) != hipSuccess) return 3;
        cap_k = nk;
    }
    if (hipMemcpy(dq, q, nq * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(dk, k, nk * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(dv, v, nk * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        return 6;
    }

    constexpr int TQ = 4;
    if (qh == 2 * kvh && hd == 128 && tokens % TQ == 0) {
        dim3 grid(kvh, tokens / TQ);
        attn_tiled_kernel<TQ><<<grid, TQ * 2 * 128,
                                (size_t)tokens * TQ * 2 * sizeof(float)>>>(
            dq, dk, dv, dout, tokens, qh, kvh, hd);
    } else {
        dim3 grid(qh, tokens);
        attn_kernel<<<grid, 128, (size_t)tokens * sizeof(float)>>>(
            dq, dk, dv, dout, tokens, qh, kvh, hd);
    }
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) { std::printf("attention_gpu: %s\n", hipGetErrorString(err)); return 5; }
    if (hipMemcpy(out, dout, nq * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 6;
    return 0;
}
