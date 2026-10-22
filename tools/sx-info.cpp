#include "sx/format.h"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <model.sx>\n", argv[0]);
        return 1;
    }
    try {
        sx::File file = sx::load(argv[1]);
        sx::validate(file);
        const sx::Header& h = file.header;
        std::printf("file: %s (%zu bytes)\n", argv[1], file.size);
        std::printf("model: %s\n", h.model);
        std::printf("version: %u  quant: %s  tensors: %u\n",
                    h.version, sx::quant_name(h.quant), h.tensor_count);
        std::printf("weights: off=%llu size=%llu\n",
                    (unsigned long long)h.weights_offset, (unsigned long long)h.weights_size);
        std::printf("gpu:     off=%llu size=%llu\n",
                    (unsigned long long)h.gpu_artifact_offset, (unsigned long long)h.gpu_artifact_size);
        std::printf("npu:     off=%llu size=%llu\n",
                    (unsigned long long)h.npu_artifact_offset, (unsigned long long)h.npu_artifact_size);
        std::printf("tokenizer: off=%llu size=%llu\n",
                    (unsigned long long)h.tokenizer_offset, (unsigned long long)h.tokenizer_size);

        for (uint32_t i = 0; i < h.tensor_count; ++i) {
            const sx::Tensor& t = file.tensors[i];
            std::printf("  [%u] %-32s dtype=%-5s rank=%u dims=",
                        i, t.name, sx::dtype_name(t.dtype), t.rank);
            for (uint32_t d = 0; d < t.rank; ++d) {
                std::printf("%s%llu", d ? "x" : "", (unsigned long long)t.dims[d]);
            }
            std::printf(" data=(%llu,%llu) scales=%u crc=0x%08x\n",
                        (unsigned long long)t.data_offset, (unsigned long long)t.data_size,
                        t.scale_count, t.crc32);
        }
        std::printf("OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sx-info: %s\n", e.what());
        return 2;
    }
}
