// tools/roce/mem.cpp
#include "mem.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>

#include "verbs.h"

namespace roce {

Buffer alloc_buffer(ibv_pd* pd, size_t len) {
    Buffer b;
    const size_t aligned = (len + (2u << 20) - 1) & ~((2u << 20) - 1);
    void* p = nullptr;
    if (posix_memalign(&p, 2u << 20, aligned) != 0) {
        fail("posix_memalign(" + std::to_string(aligned) + ") failed");
    }
    std::memset(p, 0, aligned);
    ibv_mr* mr = ibv_reg_mr(pd, p, aligned,
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                IBV_ACCESS_REMOTE_READ);
    if (mr == nullptr) {
        std::free(p);
        fail(std::string("ibv_reg_mr: ") + std::strerror(errno));
    }
    b.addr = p;
    b.len = aligned;
    b.mr = mr;
    return b;
}

void free_buffer(Buffer& b) {
    if (b.mr != nullptr) {
        ibv_dereg_mr(b.mr);
        b.mr = nullptr;
    }
    if (b.addr != nullptr) {
        std::free(b.addr);
        b.addr = nullptr;
    }
    b.len = 0;
}

void fill_pattern(void* p, size_t len, uint32_t seed) {
    auto* q = static_cast<uint32_t*>(p);
    const size_t words = len / sizeof(uint32_t);
    uint32_t x = seed * 2654435761u + 1u;
    for (size_t i = 0; i < words; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        q[i] = x;
    }
    auto* rest = static_cast<uint8_t*>(p) + words * sizeof(uint32_t);
    for (size_t i = 0; i < len - words * sizeof(uint32_t); ++i) rest[i] = static_cast<uint8_t>(x + i);
}

uint64_t checksum(const void* p, size_t len) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace roce
