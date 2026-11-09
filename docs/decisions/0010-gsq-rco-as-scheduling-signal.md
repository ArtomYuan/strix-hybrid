# 0010 — GSQ-RCO non-uniform quantization is a scheduling input

**Date:** 2026-11-10
**Status:** accepted

## Context

GSQ-RCO-GGUF checkpoints carry per-tensor (and within-tensor, per-group) quantization types that are not
uniform: different layers and different experts end up at different bit widths and therefore different
byte sizes. A loader that merely "supports the format" throws that information away at load time and
presents the engine with an undifferentiated blob.

## Options

1. Treat quantization as a load-time concern only: dequantize or repack to one internal type, then schedule.
2. Keep the per-tensor type and size, and hand them to the Placement Engine as first-class scheduling signals.
3. Invent a new container that encodes placement hints explicitly.

## Decision

**Option 2.** `engine/loader/` parses GGUF tensor-by-tensor: quant type, byte size, shape, and (where
present) group size. Those become inputs to the Placement Engine, which decides VRAM / RAM / SSD residency
per tensor and per expert. No repack on the critical path; the compute backend consumes the quantized form
as-is.

## Evidence

Carried from the lab: at a fixed memory budget, smaller resident units mean more units cached. The lab
measured expert/block sizes in bytes and their effect on how much could stay resident — the mechanism is
size, not bit width in the abstract. Option 1 was measured in the lab in a different guise (repack on
load) and showed up as the single largest fixed cost: 63% of a 0.79 s fixed decode stage was GGUF load
work, which is why loading must stay a map-and-go operation.

## Consequences

- The Placement Engine's cost model is in **bytes and hotness**, which makes it portable across backends.
- Quantization type changes (a requant pass) change placement, so a requant must be re-measured, not assumed.
- Option 3 is off the table for v1: standard GGUF keeps interoperability with llama.cpp/ggml tooling.

## Revisit trigger

A checkpoint whose per-tensor metadata is too coarse to drive placement (for example, one quant type per
file), or a backend that cannot consume mixed quant types without repack.
