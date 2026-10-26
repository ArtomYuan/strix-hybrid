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
    if (argc != 6) { std::printf("usage: %s model.sx single.xclbin single.bin wa.xclbin wa.bin\n", argv[0]); return 1; }
    auto f = sx::load(argv[1]);
    const auto* w = find(f, "model.layers.8.mlp.down_proj.weight");
    if (!w) { std::printf("no q\n"); return 1; }
    const int8_t* wq = reinterpret_cast<const int8_t*>(f.base + w->data_offset);

    constexpr int T = 512;
    std::vector<int8_t> A(T*T), B(T*2048);
    for (int i = 0; i < T*T; ++i) A[i] = (int8_t)((i % 11) - 5);
    // B[k][n] = W[n][k] for the first 512x512 tile.
    for (int n = 0; n < 2048; ++n)
        for (int k = 0; k < T; ++k)
            B[k*2048+n] = wq[n*6144 + k];

    std::vector<int32_t> C1(T*T), C2(T*T);
    sx::NpuXrtBackend b1, b2;
    std::string e;
    if (!b1.open(argv[2], argv[3], &e)) { std::printf("b1 %s\n", e.c_str()); return 2; }
    if (!b2.open(argv[4], argv[5], &e)) { std::printf("b2 %s\n", e.c_str()); return 3; }
    if (!b1.run(T, T, T, A.data(), B.data(), C1.data(), &e)) { std::printf("r1 %s\n", e.c_str()); return 4; }
    if (!b2.run(T, T, T, A.data(), B.data(), C2.data(), &e)) { std::printf("r2 %s\n", e.c_str()); return 5; }

    int64_t maxd = 0; int first = -1;
    for (int i = 0; i < T*T; ++i) {
        int64_t d = (int64_t)C1[i] - C2[i]; if (d < 0) d = -d;
        if (d > maxd) { maxd = d; first = i; }
    }
    std::printf("max_abs=%lld first=%d c1=%d c2=%d\n", (long long)maxd, first,
                first >= 0 ? C1[first] : 0, first >= 0 ? C2[first] : 0);
    return maxd == 0 ? 0 : 2;
}
