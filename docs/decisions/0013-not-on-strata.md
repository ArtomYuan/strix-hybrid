# 0013 — Do not bolt multi-machine support onto Strata

**Date:** 2026-11-10
**Status:** accepted

## Context

Strata is the tiered single-machine engine on the table: it already does RAM/VRAM/SSD layering well, and
its design centre is intra-machine resource tiering. Cross-machine work is not in its design goals. Our
engine needs two things: tiered placement **and** cross-machine parallelism (TP=2 for MLA/attention, EP
for experts).

## Options

1. Extend Strata with a two-machine transport layer.
2. Write our own scheduler (Placement Engine + Hybrid Parallel Scheduler) over a replaceable compute
   backend (ggml / llama.cpp adapters).
3. Use llama.cpp's existing distributed experiments as-is.

## Decision

**Option 2.** Scheduling, communication and quantization-aware loading are ours. Kernels and device
backends are delegated and stay replaceable. llama.cpp / ggml remains a compute backend and a reference
implementation, not the thing we are patching.

## Evidence

- Design-goal mismatch: cross-machine is a non-goal for Strata, so option 1 means carrying a fork against a
  moving upstream — the same cost the lab already paid and recorded against XRT version churn
  (ADR 0008: three XRT versions rejected, each blocking a path).
- The lab's own conclusion was that the value we add is scheduling and accounting, not kernels: the ten
  optimisation rounds were overwhelmingly about placement and repetition, not arithmetic.
- Option 3 is unavailable as a plan: those distributed efforts do not cover GSQ-RCO-driven placement
  (ADR 0010) or the local-first expert routing this engine needs (ADR 0012).

## Consequences

- A backend adapter boundary is mandatory from day one (`engine/backend/`), otherwise "replaceable backend"
  becomes a slogan.
- Strata remains a comparison baseline and a possible backend candidate; we do not inherit its roadmap.
- We own the measurement discipline: every gate number carries its methodology (lab rule, carried over).

## Revisit trigger

A version of Strata (or another tiered engine) that ships cross-machine placement with published numbers
beating our E3/E4 gates, in which case adopting beats maintaining.
