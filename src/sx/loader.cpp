#include "sx/format.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sx {

namespace {

uint32_t crc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

void require_range(uint64_t offset, uint64_t length, uint64_t file_size, const char* what) {
    if (offset > file_size || length > file_size - offset) {
        throw std::runtime_error(std::string("range out of bounds: ") + what);
    }
}

} // namespace

File load(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("open failed: " + path + ": " + std::strerror(errno));
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < (off_t)kHeaderSize) {
        ::close(fd);
        throw std::runtime_error("file too small: " + path);
    }

    void* map = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) {
        throw std::runtime_error("mmap failed: " + path);
    }

    File file;
    file.base = static_cast<const uint8_t*>(map);
    file.size = (size_t)st.st_size;
    std::memcpy(&file.header, file.base, sizeof(Header));

    const Header& h = file.header;
    if (h.magic != kMagic) throw std::runtime_error("bad magic (not a .sx file)");
    if (h.version != kVersion) throw std::runtime_error("unsupported .sx version");
    if (h.header_size != kHeaderSize) throw std::runtime_error("bad header size");
    if (h.endianness != 1) throw std::runtime_error("only little-endian is supported");
    if (h.tensor_count > 1000000) throw std::runtime_error("unreasonable tensor count");
    if (h.tensor_table_size != (uint64_t)h.tensor_count * kTensorEntrySize) {
        throw std::runtime_error("tensor table size does not match tensor count");
    }

    require_range(h.tensor_table_offset, h.tensor_table_size, file.size, "tensor table");
    file.tensors.resize(h.tensor_count);
    std::memcpy(file.tensors.data(), file.base + h.tensor_table_offset, h.tensor_table_size);

    return file;
}

void validate(const File& file) {
    const Header& h = file.header;
    require_range(h.weights_offset, h.weights_size, file.size, "weights");
    require_range(h.gpu_artifact_offset, h.gpu_artifact_size, file.size, "gpu artifact");
    require_range(h.npu_artifact_offset, h.npu_artifact_size, file.size, "npu artifact");
    require_range(h.tokenizer_offset, h.tokenizer_size, file.size, "tokenizer");

    for (const auto& t : file.tensors) {
        if (t.name[kMaxName - 1] != '\0') {
            throw std::runtime_error("tensor name is not NUL-terminated");
        }
        if (t.rank > kMaxRank) {
            throw std::runtime_error(std::string("tensor rank too large: ") + t.name);
        }
        require_range(t.data_offset, t.data_size, file.size, t.name);
        if (t.scale_count > 0) {
            require_range(t.scale_offset, (uint64_t)t.scale_count * 2, file.size, t.name);
        }
        if (t.crc32 != 0) {
            uint32_t actual = crc32(file.base + t.data_offset, (size_t)t.data_size);
            if (actual != t.crc32) {
                throw std::runtime_error(std::string("crc mismatch: ") + t.name);
            }
        }
    }
}

const char* dtype_name(uint32_t dtype) {
    switch (static_cast<DType>(dtype)) {
        case DType::Int8: return "int8";
        case DType::Int16: return "int16";
        case DType::Float16: return "f16";
        case DType::Float32: return "f32";
        case DType::Int32: return "int32";
        default: return "unknown";
    }
}

const char* quant_name(uint32_t quant) {
    switch (static_cast<Quant>(quant)) {
        case Quant::None: return "none";
        case Quant::Int8PerChannel: return "int8-per-channel";
        case Quant::Int8PerGroup: return "int8-per-group";
        default: return "unknown";
    }
}

} // namespace sx
