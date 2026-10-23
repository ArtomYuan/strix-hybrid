#pragma once

#include <cstddef>
#include <vector>

namespace sx {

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

}  // namespace sx
