# strix-hybrid

**A Strix Halo-native inference engine: NPU + GPU, one model format, one load.**

This is not a fork of `strix.cpp`. It is a separate engine designed around the Strix Halo SoC:

- **one `.sx` model file** containing weights, tensor metadata, tokenizer, and per-backend executable artifacts;
- **one mmap + one load**: weights live in a pinned shared-memory arena, visible to both GPU and NPU;
- **GPU backend** for decode and latency-critical work;
- **NPU backend** for prefill, background work, and sidecar models;
- **shared KV arena** for handoff between backends;
- **PD-aware scheduler** that assigns requests by phase and SLO.

## Status

**P1 complete. P2a complete; P2b blocked.**

- `.sx` v1 format and pinned dual-view loader are implemented and tested.
- Qwen3-1.7B converted to `.sx`: 311 tensors, 2.04 GB.
- GPU layer-0 RMSNorm + QKV runs from the `.sx` arena: `max_abs=2.1e-06`.
- NPU layer-0 is blocked by XRT/IRON alignment: XRT 2.25 cannot run the IRON xclbin; XRT 2.21 sees no device.

P0 established the constraints. It did not cancel the project.

## P0 findings (constraints, not a verdict)

| Finding | Number | Design consequence |
|:--|--:|:--|
| NPU INT8 GEMM, 2048×2048×6144 | 5.50 TFLOPS | NPU prefill is slower than GPU |
| NPU GEMM asymptote | 7.72 TFLOPS | kernel efficiency, not missing cores |
| GPU rocBLAS INT8, same shape | 46.18 TFLOPS | GPU remains the decode/prefill workhorse |
| NPU single-core MAC peak | 1.106 TFLOPS/core | hardware can sustain ~35 TOPS across 32 cores |
| NPU single-core GEMM with DMA | 0.431 TFLOPS/core | data movement is the bottleneck |
| Ryzen AI Llama-3.2-1B prefill | 2125 tok/s | official NPU LLM works |
| GPU Llama-3.2-1B Q4 prefill | 7327 tok/s | NPU prefill ≈ 29% of GPU |
| Ryzen AI Llama-3.2-1B decode | 49.5 tok/s | NPU decode is not the main path |
| BERT bge-small on NPU | 5.96 ms / 128 tok | NPU is useful for embedding-class models |
| HIP mapped host memory + XRT `host_only` userptr | OK | one shared buffer is possible |

Open issues:

- XRT 2.25 rejects ELF-created `hw_context` at kernel creation;
- IRON 1.3.4 is pinned to the XRT 2.21 pyxrt ABI;
- NPU kernel DMA from an imported `host_only` BO is not yet verified.

## Design

```text
.sx file
  header / metadata / quant spec / tensor table
  weights (INT8 per-channel, one copy)
  GPU artifact (gfx1151)
  NPU artifact (aie2p 6x8)
  tokenizer
        |
        | mmap once
        v
loader
  - pin file pages
  - GPU view: hipHostRegister + hipHostGetDevicePointer
  - NPU view: xrt::bo(host_only, userptr)
  - no dequant, no repack, no conversion
        |
        +-------------------+
        v                   v
  GPU backend          NPU backend
  HIP / ROCm           AIE / XRT
        |                   |
        +---------+---------+
                  v
runtime
  KV arena (shared, paged, FP16)
  graph executors (one per backend)
  PD scheduler (NPU prefill / GPU decode)
  fallback to GPU on NPU failure
```

## Milestones

1. `.sx` format specification and a reference loader.
2. One Qwen3-1.7B layer: NPU prefill + GPU decode, KV handoff, numerical match.
3. Full Qwen3-1.7B prefill/decode split.
4. Request scheduler with NPU and GPU pools.
5. Performance and SLO validation at concurrency 4–8.

Format specification: [docs/format/sx-format.md](docs/format/sx-format.md).

## Repository layout

```text
docs/        design, format spec, benchmarks
bench/       microbenchmarks and backend probes
src/         engine source (loader, runtime, backends)
tools/       sx compiler / validator
```

## License

Apache-2.0. See [LICENSE](LICENSE).
