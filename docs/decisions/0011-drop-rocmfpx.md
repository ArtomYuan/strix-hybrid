# 0011 — Drop ROCmFPX

**Date:** 2026-11-10
**Status:** accepted

## Context

ROCmFPX was explored as a native low-bit format on the AMD stack: it needs a tensor type the upstream
ggml/llama.cpp line does not carry, and it was used for a few published checkpoints. The new engine is
designed around two machines and a replaceable compute backend.

## Options

1. Adopt ROCmFPX as the engine's model format.
2. Stay on standard GGUF (including GSQ-RCO variants) and keep ROCmFPX as an offline publishing format only.
3. Fork ggml to carry a ROCmFPX tensor type.

## Decision

**Option 2.** The engine reads standard GGUF. GSQ-RCO-GGUF is standard GGUF, so it is compatible by
construction. ROCmFPX stays outside the engine: no tensor-type extension, no fork.

## Evidence

- A cross-machine engine multiplies the cost of any format lock-in: both sides must carry the same reader,
  and a forked ggml has to be re-merged on every upstream change.
- The lab's production-side decision was already "production path = the mature implementation plus an
  official sidecar" (ADR 0003), and the ROCmFPX tensor type is explicitly not interchangeable with that
  stack.
- Compatibility cost is not theoretical: format-specific tensor types broke tool interop in our own setup
  records (published checkpoints could not be consumed by the upstream engine line).

## Consequences

- Loader work shrinks to GGUF parsing plus quant-type metadata (ADR 0010).
- Any ROCmFPX asset must be converted to GGUF to be used by this engine, or stays outside it.
- The fork option (3) is closed unless a measured win exists that GGUF cannot express.

## Revisit trigger

A model family that is only distributed in ROCmFPX **and** shows a measured quality or throughput advantage
large enough to justify maintaining a private ggml fork.
