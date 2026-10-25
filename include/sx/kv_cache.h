#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sx {

constexpr uint32_t kKvMagic = 0x31564b53; // "SKV1"
constexpr uint32_t kKvVersion = 1;
constexpr uint32_t kKvHeaderSize = 128;

struct KvHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t header_size;
    uint32_t dtype;      // 1 = float32
    uint32_t layer;
    uint32_t tokens;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint64_t k_offset;
    uint64_t v_offset;
    uint64_t k_bytes;
    uint64_t v_bytes;
    uint64_t reserved[8];
};
static_assert(sizeof(KvHeader) == kKvHeaderSize, "KvHeader must be 128 bytes");

// Per-layer KV cache. Layout is [tokens][kv_heads * head_dim], row-major.
struct KvCache {
    int tokens = 0;
    int kv_heads = 0;
    int head_dim = 0;
    std::vector<float> k;
    std::vector<float> v;

    void reset(int t, int heads, int dim) {
        tokens = t;
        kv_heads = heads;
        head_dim = dim;
        k.assign((size_t)t * heads * dim, 0.0f);
        v.assign((size_t)t * heads * dim, 0.0f);
    }

    size_t bytes() const {
        return (k.size() + v.size()) * sizeof(float);
    }
};

// Write one .kv file with a 128-byte header. Throws on I/O failure.
void save_kv(const std::string& path, int layer, const std::vector<float>& k,
             const std::vector<float>& v, int tokens, int kv_heads, int head_dim);

// Read and validate one .kv file.
KvCache load_kv(const std::string& path);

}  // namespace sx
