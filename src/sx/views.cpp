#include "sx/views.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef SX_WITH_HIP
#include <hip/hip_runtime.h>
#endif

#ifdef SX_WITH_XRT
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#endif

namespace sx {

namespace {
constexpr size_t kPage = 4096;
size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
} // namespace

Views map_views(const File& file, bool want_gpu, bool want_npu) {
    if (file.header.weights_offset % kPage != 0) {
        throw std::runtime_error("weights section is not 4096-byte aligned");
    }
    if (file.header.weights_size == 0) {
        throw std::runtime_error("empty weights section");
    }

    Views v;
    v.weights_size = (size_t)file.header.weights_size;
    v.arena_size = round_up(v.weights_size, kPage);

#ifdef SX_WITH_HIP
    if (want_gpu) {
        hipError_t e = hipHostMalloc(&v.arena, v.arena_size, hipHostMallocMapped);
        if (e != hipSuccess) {
            throw std::runtime_error(std::string("hipHostMalloc failed: ") + hipGetErrorString(e));
        }
        v.gpu_host = v.arena;
        e = hipHostGetDevicePointer(&v.gpu_device, v.arena, 0);
        if (e != hipSuccess) {
            hipHostFree(v.arena);
            v.arena = nullptr;
            throw std::runtime_error(std::string("hipHostGetDevicePointer failed: ") + hipGetErrorString(e));
        }
        v.gpu_registered = true;
    }
#else
    if (want_gpu) throw std::runtime_error("built without HIP support");
#endif

    if (!v.arena) {
        if (posix_memalign(&v.arena, kPage, v.arena_size) != 0 || !v.arena) {
            throw std::runtime_error("posix_memalign failed");
        }
    }

    std::memcpy(v.arena, file.base + file.header.weights_offset, v.weights_size);
    v.weights = static_cast<const uint8_t*>(v.arena);

#ifdef SX_WITH_XRT
    if (want_npu) {
        try {
            xrt::device dev(0);
            auto* bo = new xrt::bo(
                dev,
                v.arena,
                v.arena_size,
                xrt::bo::flags::host_only,
                0);
            v.npu_bo = bo;
            v.npu_host = bo->map();
            v.npu_imported = true;
        } catch (const std::exception& e) {
#ifdef SX_WITH_HIP
            if (v.gpu_registered) {
                hipHostFree(v.arena);
                v.arena = nullptr;
                v.gpu_registered = false;
            }
#endif
            throw std::runtime_error(std::string("XRT userptr import failed: ") + e.what());
        }
    }
#else
    if (want_npu) throw std::runtime_error("built without XRT support");
#endif

    return v;
}

void unmap_views(Views& v) {
#ifdef SX_WITH_XRT
    delete static_cast<xrt::bo*>(v.npu_bo);
    v.npu_bo = nullptr;
#endif
#ifdef SX_WITH_HIP
    if (v.gpu_registered) {
        hipHostFree(v.arena);
        v.gpu_registered = false;
    } else {
        std::free(v.arena);
    }
#else
    std::free(v.arena);
#endif
    v.arena = nullptr;
}

} // namespace sx
