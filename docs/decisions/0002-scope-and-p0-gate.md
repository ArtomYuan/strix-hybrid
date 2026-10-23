# 0002 — P0 as a go/no-go gate, then archive

- Date: 2026-10-19 to 2026-10-22
- Status: superseded by 0004
- Owner: 赛希

## Context

The original goal was a Strix Halo-native engine with NPU prefill and GPU decode. Before building the engine, P0 measured whether the NPU could provide useful GEMM throughput.

Measured results:

| Measurement | Result |
|:--|:--|
| NPU INT8 GEMM, 8 columns, 32×64×128 | 5.50 TFLOPS |
| NPU INT8 GEMM, K=32768 | 7.72 TFLOPS |
| GPU rocBLAS INT8 | 46.18 TFLOPS |
| NPU official Llama-3.2-1B prefill | 2125 tok/s |
| GPU same model prefill | 7327 tok/s |
| NPU BERT embedding | 5.96 ms vs CPU 10.05 ms |

The NPU was clearly weaker than the GPU for LLM prefill, but its BERT sidecar result was useful.

## Options

### A. Treat P0 as a go/no-go gate

If the NPU cannot beat the GPU on the target GEMM, stop the engine and archive the repository.

### B. Treat P0 as constraints for the engine design

Keep building the engine with NPU as a second prefill pool or sidecar, and use the numbers to choose its role.

## Decision

At the time, **A** was chosen: P0 was treated as a gate, the project was marked failed, and `strix-hybrid` was archived.

## Evidence

- P0/P0b/P0c benchmark documents.
- Commit `d4edd56` marked the repository `ARCHIVED`.

## Consequences

- The repository was treated as a research archive.
- P1–P6 were not executed.
- This interpretation was later rejected: P0 measured a component, not the viability of the engine.

## Revisit trigger

Reopened by 0004 after clarifying that the original goal was an engine with its own model format, not a single NPU prefill benchmark.
