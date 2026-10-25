#include "sx/kv_cache.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace sx {

void save_kv(const std::string& path, int layer, const std::vector<float>& k,
             const std::vector<float>& v, int tokens, int kv_heads, int head_dim) {
    if (k.size() != v.size())
        throw std::runtime_error("KV size mismatch");
    const uint64_t kv_bytes = k.size() * sizeof(float);
    KvHeader h{};
    h.magic = kKvMagic;
    h.version = kKvVersion;
    h.header_size = kKvHeaderSize;
    h.dtype = 1;
    h.layer = (uint32_t)layer;
    h.tokens = (uint32_t)tokens;
    h.kv_heads = (uint32_t)kv_heads;
    h.head_dim = (uint32_t)head_dim;
    h.k_offset = kKvHeaderSize;
    h.v_offset = kKvHeaderSize + kv_bytes;
    h.k_bytes = kv_bytes;
    h.v_bytes = kv_bytes;

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open " + path);
    bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 &&
              std::fwrite(k.data(), 1, kv_bytes, f) == kv_bytes &&
              std::fwrite(v.data(), 1, kv_bytes, f) == kv_bytes;
    std::fclose(f);
    if (!ok) throw std::runtime_error("short write " + path);
}

KvCache load_kv(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    KvHeader h{};
    if (std::fread(&h, sizeof(h), 1, f) != 1 || h.magic != kKvMagic ||
        h.version != kKvVersion || h.header_size != kKvHeaderSize || h.dtype != 1) {
        std::fclose(f);
        throw std::runtime_error("bad KV header " + path);
    }
    KvCache c;
    c.tokens = (int)h.tokens;
    c.kv_heads = (int)h.kv_heads;
    c.head_dim = (int)h.head_dim;
    const size_t n = (size_t)h.k_bytes / sizeof(float);
    c.k.resize(n);
    c.v.resize(n);
    bool ok = std::fseek(f, (long)h.k_offset, SEEK_SET) == 0 &&
              std::fread(c.k.data(), 1, h.k_bytes, f) == h.k_bytes &&
              std::fseek(f, (long)h.v_offset, SEEK_SET) == 0 &&
              std::fread(c.v.data(), 1, h.v_bytes, f) == h.v_bytes;
    std::fclose(f);
    if (!ok) throw std::runtime_error("short read " + path);
    return c;
}

}  // namespace sx
