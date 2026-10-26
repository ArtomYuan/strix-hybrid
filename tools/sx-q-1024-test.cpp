#include "sx/format.h"
#include "sx/npu_backend.h"
#include <cstdio>
#include <cstdint>
#include <vector>

static const sx::Tensor* find(const sx::File& f, const std::string& n) {
    for (auto& t : f.tensors) if (t.name == n) return &t;
    return nullptr;
}

int main(int argc, char** argv) {
    if (argc != 4) { std::printf("usage: %s model.sx xclbin insts\n", argv[0]); return 1; }
    auto f = sx::load(argv[1]);
    const auto* w = find(f, "model.layers.8.self_attn.q_proj.weight");
    const int8_t* wq = reinterpret_cast<const int8_t*>(f.base + w->data_offset);
    constexpr int M = 512, K = 512, N = 1024, OUT = 2048, IN = 2048;

    sx::NpuXrtBackend be; std::string e;
    if (!be.open(argv[2], argv[3], &e)) { std::printf("open %s\n", e.c_str()); return 2; }

    int bad = 0;
    for (int kt = 0; kt < IN / K; ++kt) {
        std::vector<int8_t> A((size_t)M * K);
        for (int i = 0; i < M * K; ++i) A[i] = (int8_t)(((i + kt * 13) % 19) - 9);
        for (int nt = 0; nt < OUT / N; ++nt) {
            std::vector<int8_t> B((size_t)K * N);
            for (int k = 0; k < K; ++k)
                for (int n = 0; n < N; ++n)
                    B[(size_t)k * N + n] = wq[(size_t)(nt * N + n) * IN + kt * K + k];
            std::vector<int32_t> C((size_t)M * N);
            if (!be.run(M, N, K, A.data(), B.data(), C.data(), &e)) { std::printf("run %s\n", e.c_str()); return 3; }
            int64_t maxd = 0;
            for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
                int32_t s = 0;
                for (int k = 0; k < K; ++k) s += (int32_t)A[(size_t)i*K+k] * B[(size_t)k*N+j];
                int64_t d = (int64_t)C[(size_t)i*N+j] - s; if (d < 0) d = -d;
                if (d > maxd) maxd = d;
            }
            std::printf("kt=%d nt=%d max_abs=%lld\n", kt, nt, (long long)maxd);
            if (maxd) ++bad;
        }
    }
    std::printf("bad=%d\n", bad);
    return bad ? 2 : 0;
}
