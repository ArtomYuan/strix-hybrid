# 0007 — NPU is a second prefill pool, not a single-request accelerator

- Date: 2026-10-23
- Status: accepted
- Owner: 赛希

## Context

The original phrase "NPU prefill + GPU decode" can be read two ways:

1. every request's prefill runs on the NPU, then decode on the GPU;
2. the engine has an NPU prefill pool and a GPU decode pool, and routes requests by SLO.

Measurements:

| Path | NPU | GPU |
|:--|:--|:--|
| Llama-3.2-1B prefill | 2125 tok/s | 7327 tok/s |
| Llama-3.2-1B decode | 49.5 tok/s | 210 tok/s |
| INT8 GEMM | 7.72 TFLOPS | 46.18 TFLOPS |

Routing every single request to the NPU would make latency worse.

## Options

### A. NPU-first per request

Every request prefill on NPU, decode on GPU.

- Con: slower TTFT than GPU for a single request.

### B. NPU as a second prefill pool

- GPU prefill pool for latency-sensitive and short prompts;
- NPU prefill pool for long prompts, batch, background, or when the GPU is saturated;
- GPU decode pool for all requests;
- route by SLO and queue depth.

### C. NPU as sidecar only

Embedding / rerank / vision only; no LLM prefill.

- Pro: simple.
- Con: does not use the NPU for the engine's main workload.

## Decision

Adopt **B** for the engine, with **C** as the production fallback described in 0003.

The NPU is not a single-request accelerator. Its value appears at concurrency 4–8 and for long prompts, not at batch 1.

## Evidence

- P0 GEMM and official LLM numbers.
- The GPU wins every single-request comparison.
- The NPU shares the same memory and power envelope, so a second pool can add system throughput without adding a device.

## Consequences

- The scheduler is part of the engine, not an afterthought.
- PD ratio must be measured, not assumed.
- Single-stream benchmarks are not the success metric; P99 TTFT and SLO goodput are.

## Revisit trigger

If NPU prefill throughput improves enough to beat the GPU per request, revisit option A.
