# 0009 — NPU stays off the v1 critical path

**Date:** 2026-11-10
**Status:** accepted

## Context

The 2026-10 experiment built a hand-written NPU path on Strix Halo (Ryzen AI MAX+ 395): INT8 kernels,
xclbin designs, XRT runtime, 28 chained layers. Ten optimisation rounds took end-to-end from 33.7 s to
2.80 s. The same machine, same 512-token prompt, running llama.cpp ROCm (F16, GPU) measured:

```text
GPU   prefill 3646 tok/s (140 ms)     decode 49.2 tok/s
NPU   prefill  198 tok/s (2.69 s)     decode   43 tok/s
```

GPU prefill is **18x** faster. Earlier microbenchmarks agree: NPU INT8 GEMM peak 7.72 TFLOPS against
GPU 46.18; single-core MAC 1.106 TFLOPS, GEMM with DMA 0.431.

## Options

1. Keep NPU in the first version of the new engine as a prefill accelerator.
2. Keep NPU as a research branch only; v1 critical path is GPU + memory tiering + cross-machine parallelism.
3. Drop the NPU work entirely.

## Decision

**Option 2.** The NPU is out of the v1 critical path. The lab's NPU code (`src/backends/npu_xrt.cpp`,
`tools/sx-npu-*.cpp`) stays compilable as a backend reference, and the kernel/xclbin rebuild recipe
stays in the archive repository, but no v1 milestone depends on NPU throughput.

## Evidence

The 18x same-machine comparison above and the GEMM peak ratios. The full round-by-round record, the
md5-verified 28-layer chain, and the xclbin rebuild recipe are in
`ArtomYuan/strix-hybrid-experiments` (private), branch `snapshot-2026-10`.

## Consequences

- v1 scope shrinks: placement, expert cache, TP/EP. No AIE toolchain dependency in the build.
- The 2.80 s figure must never be quoted as an engine target; it is a lab result on a path we are not shipping.
- If the NPU returns, it enters as a backend behind the same Placement Engine, not as a special code path.

## Revisit trigger

A measured case where NPU prefill beats GPU prefill on the same model and same prompt length on the same
machine, with the numbers reproducible through the archived rebuild recipe.
