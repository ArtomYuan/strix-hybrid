# strix-hybrid

**Private research engine for heterogeneous LLM inference on AMD Strix Halo (gfx1151).**

The goal is to split the two phases of inference across two compute units:

- **prefill → NPU** (AMD XDNA2, AI Engine kernels via XRT / IRON, not ONNX)
- **decode → GPU** (ROCm/HIP)
- **KV cache** stays in a shared UMA arena, written by the NPU and read by the GPU

This is not a fork of `strix.cpp`. The existing engine remains the production GPU baseline; this repository is a separate architecture.

## Status

**P0 — not started.** No working NPU kernel yet. No benchmarks yet.

The first milestone is a single INT8 GEMM kernel on the XDNA NPU, compared against the GPU. If that does not win, the rest of the roadmap does not proceed.

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Scope

In scope:

- NPU prefill kernels (GEMM, FFN, attention pieces as needed)
- XRT host runtime and shared KV arena
- a prefill/decode scheduler with GPU fallback
- a backend-aware quantization layer

Out of scope for now:

- changing `strix.cpp`
- ONNX Runtime as the core runtime
- replacing ROCmFPX on the GPU side
- training or fine-tuning

## License

Apache-2.0. See [LICENSE](LICENSE).
