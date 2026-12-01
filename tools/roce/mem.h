// tools/roce/mem.h — registered host buffers and cheap checksums.
#pragma once

#include <infiniband/verbs.h>

#include <cstddef>
#include <cstdint>

namespace roce {

struct Buffer {
    void* addr = nullptr;
    size_t len = 0;
    ibv_mr* mr = nullptr;
};

// 2 MiB-aligned allocation + ibv_reg_mr (RW). Throws on failure.
Buffer alloc_buffer(ibv_pd* pd, size_t len);
void free_buffer(Buffer& b);

void fill_pattern(void* p, size_t len, uint32_t seed);
uint64_t checksum(const void* p, size_t len);  // FNV-1a 64

}  // namespace roce
