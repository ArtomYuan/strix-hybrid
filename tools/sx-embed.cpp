// Token embedding straight from the .sx weights.
//
//   sx-embed <model.sx> <out.bin> <token_id>... [--seq N]
//
// Writes a N x 2048 f32 hidden state: rows for the given token ids are looked
// up in model.embed_tokens.weight (int8, fp16 per-row scale) and dequantised;
// the remaining rows are zero-filled. Qwen3-1.7B ties embed_tokens and
// lm_head, so this reads the same tensor data the lm_head GEMV uses.
//
// This replaces the torch subprocess on the Arc card. CRC validation is
// deliberately not repeated (see sx-first-token.cpp).
#include "sx/format.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int HIDDEN = 2048;
constexpr int SEQ = 512;

using Clock = std::chrono::steady_clock;

const sx::Tensor* find_tensor(const sx::File& f, const std::string& name) {
    for (const auto& t : f.tensors) {
        if (name == t.name) return &t;
    }
    return nullptr;
}

float half_to_float(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, sizeof(v));
    return (float)v;
}

const sx::Tensor* require_tensor(const sx::File& f, const char* name) {
    const sx::Tensor* t = find_tensor(f, name);
    if (!t) throw std::runtime_error(std::string("missing tensor: ") + name);
    if (t->data_offset > f.size || t->data_size > f.size - t->data_offset) {
        throw std::runtime_error(std::string("tensor out of file range: ") + name);
    }
    if (t->scale_count > 0 &&
        (t->scale_offset > f.size || (uint64_t)t->scale_count * 2 > f.size - t->scale_offset)) {
        throw std::runtime_error(std::string("scales out of file range: ") + name);
    }
    return t;
}

long parse_long(const char* s, const char* what) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (!s[0] || !end || *end != '\0') {
        throw std::runtime_error(std::string("bad ") + what + ": " + s);
    }
    return v;
}

void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <model.sx> <out.bin> <token_id>... [--seq N]\n"
                 "       %s <model.sx> <token_id>... --out <out.bin> [--seq N]\n",
                 argv0, argv0);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path, out_path;
    std::vector<std::string> positional;
    std::vector<int> ids;
    int seq = SEQ;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--seq" && i + 1 < argc) {
                seq = (int)parse_long(argv[++i], "seq");
            } else if (arg == "--out" && i + 1 < argc) {
                out_path = argv[++i];
            } else {
                positional.push_back(argv[i]);
            }
        }
        // Either: <model.sx> <out.bin> <token_id>..., or <model.sx> <token_id>...
        // with --out. The second form is what the profiling instructions use.
        size_t id_start = 1;
        if (positional.size() < 2) {
            usage(argv[0]);
            return 2;
        }
        model_path = positional[0];
        if (out_path.empty()) {
            out_path = positional[1];
            id_start = 2;
        }
        if (positional.size() <= id_start) {
            usage(argv[0]);
            return 2;
        }
        for (size_t i = id_start; i < positional.size(); ++i) {
            ids.push_back((int)parse_long(positional[i].c_str(), "token id"));
        }
        if (seq < 1 || seq > 4096) throw std::runtime_error("seq out of range 1..4096");

        const auto t0 = Clock::now();
        sx::File f = sx::load(model_path);
        const sx::Tensor* emb = require_tensor(f, "model.embed_tokens.weight");
        if (emb->dtype != (uint32_t)sx::DType::Int8 || emb->rank != 2 ||
            emb->dims[1] != HIDDEN) {
            throw std::runtime_error("model.embed_tokens.weight is not int8[V][2048]");
        }
        const int vocab = (int)emb->dims[0];
        if (emb->scale_count != (uint32_t)vocab) {
            throw std::runtime_error("model.embed_tokens.weight scale_count != vocab");
        }

        std::vector<float> out((size_t)seq * HIDDEN, 0.0f);
        const int8_t* w = reinterpret_cast<const int8_t*>(f.base + emb->data_offset);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(f.base + emb->scale_offset);
        const int rows = (int)ids.size() < seq ? (int)ids.size() : seq;
        for (int row = 0; row < rows; ++row) {
            const int id = ids[(size_t)row];
            if (id < 0 || id >= vocab) {
                throw std::runtime_error("token id out of range: " + std::to_string(id));
            }
            const float scale = half_to_float(scales[id]);
            const int8_t* src = w + (size_t)id * HIDDEN;
            float* dst = out.data() + (size_t)row * HIDDEN;
            for (int j = 0; j < HIDDEN; ++j) dst[j] = (float)src[j] * scale;
        }
        const double embed_s = std::chrono::duration<double>(Clock::now() - t0).count();

        std::FILE* fo = std::fopen(out_path.c_str(), "wb");
        if (!fo) throw std::runtime_error("cannot open " + out_path);
        const bool ok = std::fwrite(out.data(), sizeof(float), out.size(), fo) == out.size();
        std::fclose(fo);
        if (!ok) throw std::runtime_error("short write " + out_path);

        std::printf("real_len %d\n", rows);
        std::printf("wrote %s %dx%d\n", out_path.c_str(), seq, HIDDEN);
        std::printf("timing embed_s=%.3f\n", embed_s);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sx-embed: %s\n", e.what());
        return 1;
    }
}
