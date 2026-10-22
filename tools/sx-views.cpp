#include "sx/format.h"
#include "sx/views.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

#ifdef SX_WITH_HIP
#include <hip/hip_runtime.h>
#endif

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <model.sx>\n", argv[0]);
        return 1;
    }
    try {
        sx::File file = sx::load(argv[1]);
        sx::validate(file);
        sx::Views views = sx::map_views(file, true, true);

        std::printf("weights: host=%p size=%zu\n", (void*)views.weights, views.weights_size);
        std::printf("gpu:     host=%p device=%p registered=%d\n",
                    views.gpu_host, views.gpu_device, (int)views.gpu_registered);
        std::printf("npu:     host=%p bo=%p imported=%d\n",
                    views.npu_host, views.npu_bo, (int)views.npu_imported);

#ifdef SX_WITH_HIP
        void* dev_buf = nullptr;
        void* host_buf = std::malloc(views.weights_size);
        if (!host_buf) throw std::runtime_error("malloc failed");
        hipError_t e = hipMalloc(&dev_buf, views.weights_size);
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        e = hipMemcpy(dev_buf, views.gpu_device, views.weights_size, hipMemcpyDeviceToDevice);
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        e = hipMemcpy(host_buf, dev_buf, views.weights_size, hipMemcpyDeviceToHost);
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        int cmp = std::memcmp(host_buf, views.weights, views.weights_size);
        std::printf("gpu readback: %s\n", cmp == 0 ? "OK" : "MISMATCH");
        hipFree(dev_buf);
        std::free(host_buf);
#else
        std::printf("gpu readback: skipped (no HIP)\n");
#endif

        sx::unmap_views(views);
        std::printf("OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sx-views: %s\n", e.what());
        return 2;
    }
}
