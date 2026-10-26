#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/experimental/xrt_ext.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s xclbin insts\n", argv[0]); return 1; }
    constexpr int M = 512, K = 512, N = 512;
    std::vector<int8_t> A((size_t)M*K), B((size_t)K*N);
    std::vector<int32_t> C((size_t)M*N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (int8_t)((i % 7) - 3);
    for (size_t i = 0; i < B.size(); ++i) B[i] = (int8_t)((i % 5) - 2);

    std::FILE* f = std::fopen(argv[2], "rb");
    std::fseek(f, 0, SEEK_END); long nb = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> instr(nb / 4);
    std::fread(instr.data(), 1, nb, f); std::fclose(f);

    xrt::device device(0);
    xrt::xclbin xclbin{std::string(argv[1])};
    device.register_xclbin(xclbin);
    xrt::hw_context ctx(device, xclbin.get_uuid());
    auto kernels = xclbin.get_kernels();
    if (kernels.empty()) { std::printf("no kernel\n"); return 2; }
    std::printf("kernel=%s\n", kernels[0].get_name().c_str());

    xrt::kernel kernel(ctx, kernels[0].get_name());

    auto bo_instr = xrt::bo(device, instr.size()*4, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    auto bo_a = xrt::bo(device, A.size(), XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    auto bo_b = xrt::bo(device, B.size(), XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    auto bo_c = xrt::bo(device, C.size()*4, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
    std::vector<xrt::bo> rtp;
    for (int i = 0; i < 2; ++i)
        rtp.emplace_back(device, 2 * sizeof(int32_t), XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6 + i));
    std::memcpy(bo_instr.map(), instr.data(), instr.size()*4);
    std::memcpy(bo_a.map(), A.data(), A.size());
    std::memcpy(bo_b.map(), B.data(), B.size());
    bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    for (int it = 0; it < 3; ++it) {
    auto run = xrt::run(kernel);
    run.set_arg(0, 3u);
    run.set_arg(1, bo_instr);
    run.set_arg(2, (uint32_t)instr.size());
    run.set_arg(3, bo_a);
    run.set_arg(4, bo_b);
    run.set_arg(5, bo_c);
    for (int i = 0; i < 2; ++i) run.set_arg(6 + i, rtp[i]);
    run.start(); run.wait();
    bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    int64_t maxd = 0; int nonzero = 0;
    auto* c = reinterpret_cast<int32_t*>(bo_c.map());
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
        int32_t s = 0; for (int k = 0; k < K; ++k) s += (int32_t)A[(size_t)i*K+k] * B[(size_t)k*N+j];
        int64_t d = (int64_t)c[(size_t)i*N+j] - s; if (d < 0) d = -d;
        if (d > maxd) maxd = d; if (s) ++nonzero;
    }
    std::printf("it=%d c0=%d max_abs=%lld nonzero=%d\n", it, c[0], (long long)maxd, nonzero);
    }
    return 0;
}
