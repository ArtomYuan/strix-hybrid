# 0005 — Custom `.sx` container instead of GGUF/ONNX

- Date: 2026-10-23
- Status: accepted
- Owner: 赛希

## Context

The engine needs one file that carries:

- shared INT8 weights;
- GPU artifact;
- NPU artifact;
- tokenizer;
- tensor table and scales.

GGUF is GPU-centric and has no NPU graph section. ONNX is graph-centric and has no shared weight/artifact layout for this engine.

## Options

### A. Extend GGUF with custom chunks

- Pro: reuse existing tooling.
- Con: GGUF tooling assumes llama.cpp layouts; custom chunks break compatibility; still no NPU artifact model.

### B. Use ONNX plus sidecar files

- Pro: standard graph format.
- Con: multiple files; load-time graph conversion; not one load.

### C. Define `.sx`

- Pro: one file, explicit tensor table, shared weights, both artifacts, tokenizer.
- Con: own tooling and versioning.

## Decision

Adopt **C**.

`.sx` v1:

```text
header        256 bytes
tensor table  N × 128 bytes
weights       INT8 per-channel, 4096-aligned
GPU artifact  gfx1151
NPU artifact  aie2p 6×8
tokenizer
```

## Evidence

- `docs/format/sx-format.md`.
- `tools/sx-convert.py` converted Qwen3-1.7B to a 2.04 GB `.sx` with 311 tensors.
- `sx-info` validates offsets and CRC.

## Consequences

- The engine owns its format and compiler.
- No GGUF/ONNX compatibility layer.
- The format is tied to gfx1151/aie2p targets; portability is explicit, not implied.

## Revisit trigger

If a standard format gains a dual-backend artifact section and shared-weight layout, evaluate replacing `.sx`.
