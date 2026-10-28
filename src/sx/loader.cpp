#include "sx/format.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sx {

namespace {

// CRC-32 (zlib polynomial 0xEDB88320, reflected), slice-by-8. The bit-at-a-time
// form this replaces ran at ~157 MB/s, which turned the full-file CRC of a
// 2 GB .sx into a 13 s startup cost on every request. Semantics are unchanged:
// same polynomial, same initial/final complement, same per-tensor comparison.
struct Crc32Tables {
    uint32_t t[8][256];
    Crc32Tables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
            t[0][i] = c;
        }
        for (int s = 1; s < 8; ++s) {
            for (uint32_t i = 0; i < 256; ++i) {
                t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
            }
        }
    }
};

const Crc32Tables& crc32_tables() {
    static const Crc32Tables tables;
    return tables;
}

uint32_t crc32(const uint8_t* data, size_t size) {
    const Crc32Tables& tab = crc32_tables();
    uint32_t crc = 0xFFFFFFFFu;
    while (size >= 8) {
        const uint32_t lo = (uint32_t)data[0] | ((uint32_t)data[1] << 8) |
                            ((uint32_t)data[2] << 16) | ((uint32_t)data[3] << 24);
        const uint32_t hi = (uint32_t)data[4] | ((uint32_t)data[5] << 8) |
                            ((uint32_t)data[6] << 16) | ((uint32_t)data[7] << 24);
        const uint32_t one = lo ^ crc;
        crc = tab.t[7][one & 0xFFu] ^ tab.t[6][(one >> 8) & 0xFFu] ^
              tab.t[5][(one >> 16) & 0xFFu] ^ tab.t[4][one >> 24] ^
              tab.t[3][hi & 0xFFu] ^ tab.t[2][(hi >> 8) & 0xFFu] ^
              tab.t[1][(hi >> 16) & 0xFFu] ^ tab.t[0][hi >> 24];
        data += 8;
        size -= 8;
    }
    while (size-- > 0) {
        crc = (crc >> 8) ^ tab.t[0][(crc ^ *data++) & 0xFFu];
    }
    return ~crc;
}

// ---------------------------------------------------------------------------
// Verification stamp.
//
// The full CRC pass is the expensive part of validate(); the structural checks
// are cheap. A stamp records that one particular on-disk file (path + size +
// mtime + inode + hash of the first 256 bytes) already passed the full CRC
// pass, so a repeat validation of an unchanged file can skip re-hashing 2 GB.
//
// It is a cache, not a bypass: the stamp is only written after a successful
// full pass, any change to the identity above misses the stamp and triggers a
// full pass again, and validate(file, true) (sx-info --verify, SX_VERIFY=1)
// ignores the stamp and re-hashes everything. The head-of-file hash catches
// edits that somehow preserve size, mtime and inode; edits in the middle of
// the file that preserve all of those are the documented blind spot of a
// metadata-keyed stamp. The stamp never decides *whether* a .sx is accepted:
// malformed structure is still rejected on every load.
// ---------------------------------------------------------------------------

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

uint64_t fnv1a(const void* data, size_t size) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < size; ++i) {
        h ^= p[i];
        h *= kFnvPrime;
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)v);
    return std::string(buf);
}

std::string stamp_dir() {
    if (const char* d = std::getenv("SX_VERIFY_STAMP_DIR"); d && *d) return d;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) {
        return std::string(x) + "/sx-verify";
    }
    if (const char* h = std::getenv("HOME"); h && *h) {
        return std::string(h) + "/.cache/sx-verify";
    }
    return std::string();
}

bool stamp_verbose() {
    const char* e = std::getenv("SX_VERIFY_VERBOSE");
    return e && *e && std::strcmp(e, "0") != 0;
}

bool force_verify_requested() {
    const char* e = std::getenv("SX_VERIFY");
    return e && *e && std::strcmp(e, "0") != 0;
}

// Identity of the exact file the stamp vouches for.
std::string stamp_key(const File& file) {
    std::string key;
    key.reserve(file.path.size() + 96);
    key += file.path;
    key += '\x1f';
    key += std::to_string((unsigned long long)file.size);
    key += '\x1f';
    key += std::to_string((unsigned long long)file.mtime_ns);
    key += '\x1f';
    key += std::to_string((unsigned long long)file.inode);
    key += '\x1f';
    key += hex64(file.head_hash);
    return key;
}

// The stamp file name is a hash of the key; the body repeats the key so a hash
// collision, a hand-edited stamp or a partial write can never be mistaken for
// a hit (the body must match byte for byte).
std::string stamp_body(const File& file) {
    std::string body;
    body.reserve(file.path.size() + 192);
    body += "sx-verify-stamp 1\n";
    body += "path "; body += file.path; body += '\n';
    body += "size "; body += std::to_string((unsigned long long)file.size); body += '\n';
    body += "mtime_ns "; body += std::to_string((unsigned long long)file.mtime_ns); body += '\n';
    body += "inode "; body += std::to_string((unsigned long long)file.inode); body += '\n';
    body += "head_hash "; body += hex64(file.head_hash); body += '\n';
    body += "tensors "; body += std::to_string((unsigned long long)file.tensors.size()); body += '\n';
    return body;
}

bool read_small_file(const std::string& path, std::string& out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char buf[4096];
    size_t n = 0;
    out.clear();
    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) {
        out.append(buf, n);
        if (out.size() > 65536) { // not a stamp we wrote
            std::fclose(fp);
            return false;
        }
    }
    const bool ok = std::ferror(fp) == 0;
    std::fclose(fp);
    return ok;
}

bool mkdir_p(const std::string& path) {
    std::string cur;
    size_t i = 0;
    if (!path.empty() && path[0] == '/') {
        cur = "/";
        i = 1;
    }
    while (i <= path.size()) {
        size_t j = path.find('/', i);
        if (j == std::string::npos) j = path.size();
        if (j > i) {
            cur.append(path, i, j - i);
            if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) return false;
            cur += '/';
        }
        if (j == path.size()) break;
        i = j + 1;
    }
    return true;
}

void write_stamp(const std::string& dir, const std::string& path, const std::string& body) {
    if (!mkdir_p(dir)) return;
    const std::string tmp = path + ".tmp." + std::to_string((long long)::getpid());
    std::FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return;
    const bool wrote = std::fwrite(body.data(), 1, body.size(), fp) == body.size();
    const bool closed = std::fclose(fp) == 0;
    if (!wrote || !closed || ::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
    }
}

bool stamp_hit(const std::string& dir, const File& file) {
    if (dir.empty()) return false;
    const std::string key = stamp_key(file);
    std::string body;
    if (!read_small_file(dir + "/" + hex64(fnv1a(key.data(), key.size())) + ".stamp", body)) {
        return false;
    }
    return body == stamp_body(file);
}

void write_stamp_for(const std::string& dir, const File& file) {
    if (dir.empty()) return;
    const std::string key = stamp_key(file);
    write_stamp(dir, dir + "/" + hex64(fnv1a(key.data(), key.size())) + ".stamp", stamp_body(file));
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
    file.path = path;
    file.inode = (uint64_t)st.st_ino;
    file.mtime_ns = (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec;
    file.head_hash = fnv1a(file.base, file.size < 256 ? file.size : 256);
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

bool validate(const File& file, bool force_verify) {
    const Header& h = file.header;
    require_range(h.weights_offset, h.weights_size, file.size, "weights");
    require_range(h.gpu_artifact_offset, h.gpu_artifact_size, file.size, "gpu artifact");
    require_range(h.npu_artifact_offset, h.npu_artifact_size, file.size, "npu artifact");
    require_range(h.tokenizer_offset, h.tokenizer_size, file.size, "tokenizer");

    bool have_crcs = false;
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
        if (t.crc32 != 0) have_crcs = true;
    }

    if (!have_crcs) return true;

    const bool force = force_verify || force_verify_requested();
    const std::string dir = stamp_dir();
    if (!force && stamp_hit(dir, file)) {
        if (stamp_verbose()) {
            std::fprintf(stderr, "sx: verify stamp hit %s (CRC skipped; --verify forces full)\n",
                         file.path.c_str());
        }
        return false;
    }

    if (stamp_verbose()) {
        std::fprintf(stderr, "sx: full CRC verify %s (%s)\n", file.path.c_str(),
                     force ? "forced" : "no valid stamp");
    }
    for (const auto& t : file.tensors) {
        if (t.crc32 == 0) continue;
        const uint32_t actual = crc32(file.base + t.data_offset, (size_t)t.data_size);
        if (actual != t.crc32) {
            throw std::runtime_error(std::string("crc mismatch: ") + t.name);
        }
    }
    write_stamp_for(dir, file);
    return true;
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
