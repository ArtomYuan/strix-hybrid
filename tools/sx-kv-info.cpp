#include "sx/kv_cache.h"
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) { std::printf("usage: %s <layerN.kv>\n", argv[0]); return 1; }
    try {
        auto kv = sx::load_kv(argv[1]);
        std::printf("tokens=%d kv_heads=%d head_dim=%d bytes=%zu\n",
                    kv.tokens, kv.kv_heads, kv.head_dim, kv.bytes());
        return 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
