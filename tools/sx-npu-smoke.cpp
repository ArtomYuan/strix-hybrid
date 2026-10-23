#include "sx/npu_backend.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <xclbin> <insts.bin>\n", argv[0]);
        return 1;
    }

    constexpr int M = 512, K = 512, N = 512;
    std::vector<int8_t> A(M * K), B(K * N);
    std::vector<int32_t> C(M * N);
    for (int i = 0; i < M * K; ++i) A[i] = (int8_t)((i % 7) - 3);
    for (int i = 0; i < K * N; ++i) B[i] = (int8_t)((i % 5) - 2);

    sx::NpuXrtBackend backend;
    std::string error;
    if (!backend.open(argv[1], argv[2], &error)) {
        std::printf("open failed: %s\n", error.c_str());
        return 1;
    }
    if (!backend.run(M, N, K, A.data(), B.data(), C.data(), &error)) {
        std::printf("run failed: %s\n", error.c_str());
        return 1;
    }

    int64_t max_abs = 0;
    int nonzero = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int32_t s = 0;
            for (int k = 0; k < K; ++k) s += (int32_t)A[i * K + k] * B[k * N + j];
            int64_t d = (int64_t)C[i * N + j] - s;
            if (d < 0) d = -d;
            if (d > max_abs) max_abs = d;
            if (s != 0) ++nonzero;
        }
    }
    std::printf("c[0]=%d c[1]=%d max_abs=%lld nonzero_ref=%d\n",
                C[0], C[1], (long long)max_abs, nonzero);
    return max_abs == 0 && nonzero > 0 ? 0 : 2;
}
