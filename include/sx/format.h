#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sx {

constexpr uint32_t kMagic = 0x31485853; // "SXH1" little-endian
constexpr uint32_t kVersion = 1;
constexpr uint32_t kHeaderSize = 256;
constexpr uint32_t kTensorEntrySize = 128;
constexpr uint32_t kMaxRank = 4;
constexpr uint32_t kMaxName = 48;

enum class DType : uint32_t {
    Int8 = 1,
    Int16 = 2,
    Float16 = 3,
    Float32 = 4,
    Int32 = 5,
};

enum class Quant : uint32_t {
    None = 0,
    Int8PerChannel = 1,
    Int8PerGroup = 2,
};

enum class Backend : uint32_t {
    Gpu = 1,
    Npu = 2,
};

struct Header {
    uint32_t magic;
    uint32_t version;
    uint32_t header_size;
    uint32_t endianness; // 1 = little
    uint32_t flags;
    uint32_t quant;
    uint32_t tensor_count;
    uint32_t reserved0;
    char model[64];
    uint64_t tensor_table_offset;
    uint64_t tensor_table_size;
    uint64_t weights_offset;
    uint64_t weights_size;
    uint64_t gpu_artifact_offset;
    uint64_t gpu_artifact_size;
    uint64_t npu_artifact_offset;
    uint64_t npu_artifact_size;
    uint64_t tokenizer_offset;
    uint64_t tokenizer_size;
    uint64_t reserved1[10];
};

static_assert(sizeof(Header) == kHeaderSize, "Header must be 256 bytes");

struct Tensor {
    char name[kMaxName];
    uint32_t dtype;
    uint32_t rank;
    uint64_t dims[kMaxRank];
    uint64_t data_offset;
    uint64_t data_size;
    uint64_t scale_offset;
    uint32_t scale_count;
    uint32_t flags;
    uint32_t crc32;
    uint32_t reserved;
};

static_assert(sizeof(Tensor) == kTensorEntrySize, "Tensor must be 128 bytes");

struct File {
    Header header;
    std::vector<Tensor> tensors;
    const uint8_t* base = nullptr;
    size_t size = 0;
    // On-disk identity, filled by load(); validate() uses it as the
    // verification-stamp key so an unchanged file is not re-hashed per run.
    std::string path;
    uint64_t inode = 0;
    uint64_t mtime_ns = 0;
    uint64_t head_hash = 0; // FNV-1a over the first min(256, size) bytes
};

// mmap and validate a .sx file. Throws std::runtime_error on malformed input.
File load(const std::string& path);

// Validate all tensor ranges, alignment and CRCs. Throws on failure. A stamp
// under $XDG_CACHE_HOME/sx-verify vouches for the CRCs of an unchanged file;
// force_verify (sx-info --verify, SX_VERIFY=1) ignores the stamp and re-hashes
// every tensor. Returns true when the full CRC pass ran, false when skipped.
bool validate(const File& file, bool force_verify = false);

const char* dtype_name(uint32_t dtype);
const char* quant_name(uint32_t quant);

} // namespace sx
