#include "sx/npu_backend.h"
#include <cstdio>
#include <cstdint>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    constexpr int T = 512;
    std::vector<int8_t> A(T*T), B(T*T);
    for (int i = 0; i < T*T; ++i) { A[i] = (int8_t)((i % 11) - 5); B[i] = (int8_t)((i % 7) - 3); }
    sx::NpuXrtBackend be; std::string e;
    if (!be.open(argv[1], argv[2], &e)) { std::printf("open %s\n", e.c_str()); return 2; }
    if (!be.start(0, T, T, T, A.data(), B.data(), &e)) { std::printf("s0 %s\n", e.c_str()); return 3; }
    if (!be.start(1, T, T, T, A.data(), B.data(), &e)) { std::printf("s1 %s\n", e.c_str()); return 4; }
    std::vector<int32_t> C1(T*T), C2(T*T);
    if (!be.wait(0, C1.data(), &e)) { std::printf("w0 %s\n", e.c_str()); return 5; }
    if (!be.wait(1, C2.data(), &e)) { std::printf("w1 %s\n", e.c_str()); return 6; }
    int64_t d = 0;
    for (int i = 0; i < T*T; ++i) { int64_t x = (int64_t)C1[i]-C2[i]; if (x<0) x=-x; if (x>d) d=x; }
    std::printf("max_abs=%lld c0=%d\n", (long long)d, C1[0]);
    return d == 0 ? 0 : 7;
}
