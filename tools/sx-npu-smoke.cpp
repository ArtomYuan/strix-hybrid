#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const char* xclbin_path = argc > 1 ? argv[1] : nullptr;
    const char* instr_path = argc > 2 ? argv[2] : nullptr;
    if (!xclbin_path || !instr_path) {
        std::printf("usage: %s <xclbin> <insts.bin>\n", argv[0]);
        return 1;
    }

    constexpr int M = 512, K = 512, N = 512;
    const size_t a_size = M * K;
    const size_t b_size = K * N;
    const size_t c_size = M * N * sizeof(int32_t);

    FILE* f = std::fopen(instr_path, "rb");
    if (!f) { std::perror("insts"); return 1; }
    std::fseek(f, 0, SEEK_END);
    long instr_bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> instr(instr_bytes / 4);
    if (std::fread(instr.data(), 1, instr_bytes, f) != (size_t)instr_bytes) return 1;
    std::fclose(f);

    auto device = xrt::device(0);
    auto xclbin = xrt::xclbin(std::string(xclbin_path));
    device.register_xclbin(xclbin);
    auto context = xrt::hw_context(device, xclbin.get_uuid());
    auto kernels = xclbin.get_kernels();
    if (kernels.empty()) { std::printf("no kernel\n"); return 1; }
    auto kernel = xrt::kernel(context, kernels[0].get_name());

    auto bo_instr = xrt::bo(device, instr_bytes, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    auto bo_a = xrt::bo(device, a_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    auto bo_b = xrt::bo(device, b_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    auto bo_c = xrt::bo(device, c_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));

    std::memcpy(bo_instr.map(), instr.data(), instr_bytes);
    std::vector<int8_t> A(M * K), B(N * K);
    for (int i = 0; i < M * K; ++i) A[i] = (int8_t)((i % 7) - 3);
    for (int i = 0; i < K * N; ++i) B[i] = (int8_t)((i % 5) - 2);
    std::memcpy(bo_a.map(), A.data(), a_size);
    std::memcpy(bo_b.map(), B.data(), b_size);

    bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto run = xrt::run(kernel);
    run.set_arg(0, 3u);
    run.set_arg(1, bo_instr);
    run.set_arg(2, (uint32_t)instr.size());
    run.set_arg(3, bo_a);
    run.set_arg(4, bo_b);
    run.set_arg(5, bo_c);
    run.start();
    run.wait();

    bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    auto* c = static_cast<int32_t*>(bo_c.map());

    int64_t max_abs = 0;
    int nonzero = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int32_t s = 0;
            for (int k = 0; k < K; ++k) s += (int32_t)A[i * K + k] * B[k * N + j];
            int64_t d = (int64_t)c[i * N + j] - s;
            if (d < 0) d = -d;
            if (d > max_abs) max_abs = d;
            if (s != 0) ++nonzero;
        }
    }
    std::printf("c[0]=%d c[1]=%d max_abs=%lld nonzero_ref=%d\n",
                c[0], c[1], (long long)max_abs, nonzero);
    return max_abs == 0 && nonzero > 0 ? 0 : 2;
}
