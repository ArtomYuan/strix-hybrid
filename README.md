# strix-hybrid — research archive

**Status: ARCHIVED (2026-10-22). Not a product roadmap.**

This repository records an attempt to build **NPU prefill + GPU decode** on AMD Strix Halo (gfx1151), with a shared KV arena. The attempt did not reach a working hybrid engine, and the original product goal is **rejected on current evidence**.

The production path remains:

- **`strix.cpp`** — GPU LLM prefill/decode with ROCmFPX.
- **Ryzen AI 1.8** — optional NPU sidecar for BERT embedding / rerank / vision; independent service, no shared KV.

## Verdict

| Question | Result |
|:--|:--|
| Can the NPU run INT8 GEMM? | Yes, but slow |
| Can it beat the GPU on prefill GEMM? | **No** |
| Can the official runtime export KV for GPU decode? | **No** |
| Can a custom NPU prefill hand KV to the GPU? | **Not demonstrated** |
| Is a separate hybrid engine justified? | **No** |

## Measured results

| Test | Result |
|:--|--:|
| NPU INT8 GEMM, 2048×2048×6144 | **5.50 TFLOPS** |
| NPU asymptote (K=32768) | **7.72 TFLOPS** |
| GPU rocBLAS INT8, same shape | **46.18 TFLOPS** |
| NPU single-core MAC peak | **1.106 TFLOPS/core** |
| NPU single-core GEMM with DMA | **0.431 TFLOPS/core** |
| Ryzen AI Llama-3.2-1B prefill | **2125 tok/s** |
| GPU Llama-3.2-1B Q4 prefill | **7327 tok/s** |
| Ryzen AI Llama-3.2-1B decode | **49.5 tok/s** |
| GPU Llama-3.2-1B Q4 decode | **210 tok/s** |
| BERT bge-small on NPU | **5.96 ms** / 128 tokens |
| BERT bge-small on CPU | **10.05 ms** / 128 tokens |

## Why it stopped

1. **NPU prefill is ~29% of GPU** on a 1B model; single-request latency is worse.
2. **Ryzen AI does not expose KV cache**, so NPU prefill cannot hand off to GPU decode.
3. **Custom IRON path is blocked** by XRT 2.25 / IRON 1.3.4 mismatch; an ELF context is rejected at kernel creation.
4. **Two weight formats** (ROCmFPX on GPU, ONNX INT4 on NPU) and two graphs remain unavoidable.
5. **Shared host memory works at the buffer level**, but kernel DMA was not verified.

## What is still useful

- The P0/P0b/P0c benchmarks as a negative result and baseline.
- The XRT `host_only` userptr finding: a HIP-mapped host buffer can be imported by XRT.
- The BERT sidecar result: NPU is useful for embedding-class models even if it cannot run the main LLM.

## Documents

- [ROADMAP.md](ROADMAP.md) — original phased plan, retained for context.
- [docs/bench/p0-npu-gemm.md](docs/bench/p0-npu-gemm.md)
- [docs/bench/p0c-single-core.md](docs/bench/p0c-single-core.md)
- [docs/bench/ryzenai-llm.md](docs/bench/ryzenai-llm.md)
- [docs/bench/bert-embedding-ryzenai.md](docs/bench/bert-embedding-ryzenai.md)
- [docs/bench/shared-memory-xrt.md](docs/bench/shared-memory-xrt.md)
- [docs/setup/395-b-npu.md](docs/setup/395-b-npu.md)

## License

Apache-2.0. See [LICENSE](LICENSE).
