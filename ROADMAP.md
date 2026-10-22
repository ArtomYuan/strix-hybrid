# strix-hybrid Roadmap

> **ARCHIVED 2026-10-22.** P0 was executed; the gate failed. P1–P6 were not started and are not planned. See [README.md](README.md) for the verdict and measured results.

**Goal (original):** NPU prefill + GPU decode on one machine, with a shared KV arena and a single request path.

**Rule:** every phase has a hard gate. If a gate fails, stop and reassess; do not start the next phase.

## P0 — NPU foundation and GEMM — FAILED

**Result:** NPU INT8 GEMM peaks at **7.72 TFLOPS** asymptotically; GPU is **46.18 TFLOPS** on the same shape. Single-core GEMM with DMA is **0.431 TFLOPS/core** against a 1.106 TFLOPS/core MAC peak.

**Gate failed.** P1–P6 are not executed.

Deliverables:

- XRT + IRON/MLIR-AIE toolchain on the Strix Halo host
- one INT8 GEMM kernel running on `/dev/accel0`
- XRT host code for DMA, tiling and double buffering
- microbenchmark: `M=2048`, `K=2048`, `N=6144`, and the QKV `N=4096` shape

Gate:

- measured NPU TOPS and effective bandwidth
- compared against the GPU on the same shapes
- if the NPU cannot beat the GPU on a standalone GEMM, **stop**

## P1 — single transformer layer

**Goal:** run one Qwen3-1.7B layer's prefill on the NPU and match the GPU.

Model: **Qwen3-1.7B** (28 layers, hidden 2048, FFN 6144, 16 Q / 8 KV heads, head dim 128).

Deliverables:

- NPU path for QKV, FFN gate/up, FFN down
- GPU reference output for the same layer
- numerical comparison: per-element error, cosine similarity

Gate:

- output matches the GPU reference within the agreed tolerance
- no silent fallback to GPU on the NPU path

## P2 — small-model prefill/decode split

**Goal:** Qwen3-1.7B full prefill on the NPU, decode on the GPU.

Deliverables:

- NPU full-prefill path
- KV handoff: NPU writes, GPU reads, same layout
- request scheduler with explicit GPU fallback
- TTFT and decode benchmarks

Gate:

- TTFT lower than GPU-only prefill
- decode throughput not worse than GPU-only
- failure path returns to GPU without hanging a request

## P3 — Qwen3-4B scale

**Goal:** repeat P2 on a larger dense model.

Deliverables:

- Qwen3-4B prefill path
- memory budget and weight-loading plan
- stability run

Gate:

- no OOM on 128 GB
- performance still holds
- numerical parity still holds

## P4 — Qwen3.8-27B hybrid

**Goal:** the real target: 65 layers, hidden 5120, FFN 17408, 24 Q / 4 KV heads, hybrid SSM/GDN, MTP head.

Deliverables:

- NPU prefill for the hybrid stack, including SSM conv/scan and gating
- KV layout compatible with the GPU decode path
- MTP stays on the GPU decode side
- end-to-end service test

Gate:

- SSM path numerically correct
- 27B prefill faster than GPU-only
- decode unchanged
- stable under repeated requests

## P5 — engineization

**Goal:** make it an engine, not a collection of kernels.

Deliverables:

- own IR / graph representation
- backend abstraction: GPU = HIP, NPU = AIE/XRT
- scheduler and server API
- fallback and observability
- no dependency on llama.cpp's graph

Gate:

- one request path, two backends
- NPU failure does not take down the server
- reproducible build and benchmark

## P6 — unified quantization

**Goal:** one block-quant format both backends can consume.

Deliverables:

- format specification
- GPU kernels (HIP) and NPU kernels (AIE) for the format
- calibration and quality evaluation
- migration path from ROCmFPX + INT8

Gate:

- quality not worse than the current split-format path
- speed not worse
- both backends produce matching outputs

## Order

P0 → P1 → P2 → P3 → P4 → P5 → P6

P5 can be designed in parallel with P2/P3, but not implemented before P4.

## Non-goals

- modifying `strix.cpp` for NPU support
- using ONNX Runtime as the core runtime
- replacing ROCmFPX on the GPU
- training or fine-tuning
- multi-node RPC pooling (revisit after P4)
