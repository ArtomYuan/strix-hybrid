# .sx model format — v1

**Purpose:** one file for the Strix Halo engine. The file is mapped once; the GPU and NPU read the same weight bytes, each through its own runtime view. No dequantization or repacking at load time.

## Layout

All integers are little-endian. Offsets are absolute from the start of the file. The weights section starts on a **4096-byte boundary**; other sections are 64-byte aligned.

```text
0                    header (256 bytes)
256                  tensor table (tensor_count × 128 bytes)
align(4096)          weights
align(64)            GPU artifact
align(64)            NPU artifact
align(64)            tokenizer
```

## Header (256 bytes)

| Field | Type | Meaning |
|:--|:--|:--|
| magic | u32 | `0x31485853` (`SXH1`) |
| version | u32 | `1` |
| header_size | u32 | `256` |
| endianness | u32 | `1` = little |
| flags | u32 | reserved |
| quant | u32 | `0` none, `1` int8 per-channel, `2` int8 per-group |
| tensor_count | u32 | number of tensor entries |
| reserved0 | u32 | must be 0 |
| model | char[64] | NUL-terminated model name |
| tensor_table_offset | u64 | |
| tensor_table_size | u64 | `tensor_count × 128` |
| weights_offset | u64 | |
| weights_size | u64 | |
| gpu_artifact_offset | u64 | |
| gpu_artifact_size | u64 | |
| npu_artifact_offset | u64 | |
| npu_artifact_size | u64 | |
| tokenizer_offset | u64 | |
| tokenizer_size | u64 | |
| reserved1 | u64[10] | must be 0 |

## Tensor entry (128 bytes)

| Field | Type | Meaning |
|:--|:--|:--|
| name | char[48] | NUL-terminated |
| dtype | u32 | 1 int8, 2 int16, 3 f16, 4 f32, 5 int32 |
| rank | u32 | ≤ 4 |
| dims | u64[4] | unused dims are 0 |
| data_offset | u64 | absolute |
| data_size | u64 | bytes |
| scale_offset | u64 | absolute; 0 if no scales |
| scale_count | u32 | number of f16 scales |
| flags | u32 | backend hints |
| crc32 | u32 | CRC-32 of the tensor data; 0 disables the check |
| reserved | u32 | must be 0 |

## Weight layout

v1 fixes the common weight layout to **row-major, contiguous, INT8 symmetric per-channel**:

- `data` is the raw INT8 tensor, row-major.
- `scale` is one f16 value per output channel (or per group for per-group quant).
- Both backends must consume this layout directly. A backend that needs tiling must pre-tile inside its own compiled artifact, not at load time.

## GPU and NPU artifacts

- **GPU artifact**: gfx1151 code object or engine-specific executable.
- **NPU artifact**: aie2p 6×8 ELF/PDI.
- Both are opaque to the loader. The runtime passes them to the respective backend.

## Loader contract

1. `mmap` the file read-only.
2. Validate magic, version, header size, endianness, tensor count and all ranges.
3. Verify CRC-32 for tensors that declare one.
4. Copy the weights range **once** into a pinned shared arena (`hipHostMallocMapped` when the GPU is present; page-aligned host memory otherwise).
5. Hand the GPU a mapped device pointer and the NPU an XRT `host_only` userptr for that same arena.
6. Do **not** dequantize, repack, or convert.
7. Each backend loads its own artifact and references tensor offsets.

A direct `mmap` of the file cannot be imported by XRT: file-backed pages are rejected with `DRM_IOCTL_AMDXDNA_CREATE_BO ... Bad address`. The pinned arena is the DMA-able handoff point.

## Versioning

- `version` is the container version, not the model version.
- New optional fields go in `reserved`; a breaking change bumps `version`.
- A v1 loader must reject unknown major versions.

## Naming of `.sx`

`.sx` is the project-local container suffix. The format magic is `SXH1` (SX Header v1). The repository does not document an expansion of "SX"; earlier statements that it stands for "Strix Hybrid" were inference, not a recorded decision. Treat the suffix as project-defined until an explicit definition is added here.
