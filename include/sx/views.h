#pragma once

#include "sx/format.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace sx {

struct Views {
    const uint8_t* weights = nullptr;
    size_t weights_size = 0;

    void* arena = nullptr;
    size_t arena_size = 0;

    void* gpu_host = nullptr;
    void* gpu_device = nullptr;
    bool gpu_registered = false;

    void* npu_host = nullptr;
    void* npu_bo = nullptr;
    bool npu_imported = false;
};

// Pin the weights range once and expose it to both backends.
// Throws std::runtime_error if a requested backend is unavailable.
Views map_views(const File& file, bool want_gpu, bool want_npu);

void unmap_views(Views& views);

// Tensor offsets are absolute file offsets; translate them into the pinned arena.
inline const uint8_t* tensor_data(const Views& v, const File& file, const Tensor& t) {
    return v.weights + (t.data_offset - file.header.weights_offset);
}

inline const uint8_t* tensor_scale(const Views& v, const File& file, const Tensor& t) {
    return t.scale_count ? v.weights + (t.scale_offset - file.header.weights_offset) : nullptr;
}

} // namespace sx
