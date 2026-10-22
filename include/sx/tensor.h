#pragma once

#include "sx/format.h"

#include <cstddef>
#include <cstdint>

namespace sx {

// Tensor offsets in the file are absolute. The loader exposes the weights
// section at Views::weights, so callers need this translation.
inline const uint8_t* tensor_data(const File& file, const Tensor& t) {
    return file.base + t.data_offset;
}

inline const uint8_t* tensor_scale(const File& file, const Tensor& t) {
    return t.scale_count ? file.base + t.scale_offset : nullptr;
}

} // namespace sx
