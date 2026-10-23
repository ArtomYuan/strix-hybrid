# 0004 — Restore `strix-hybrid` as the active engine project

- Date: 2026-10-23
- Status: accepted; supersedes 0002
- Owner: 赛希

## Context

The original goal was clarified: `strix-hybrid` is a Strix Halo-native inference engine with:

- its own model format;
- one load;
- NPU + GPU;
- shared memory;
- its own scheduler.

P0 measured one component (NPU GEMM) and one runtime (official LLM), not the viability of that engine. Archiving the repository on that basis was a scope error.

## Options

### A. Keep the archive

Leave the repository archived and pursue only `strix.cpp` + Ryzen AI.

### B. Restore as active

Remove the archive banner, restore the roadmap around the original goal, keep P0 as constraints.

## Decision

Adopt **B**.

The repository is active again. P0 data is retained as evidence for NPU role selection, not as a cancellation.

## Evidence

- Commit `a6ec351` restored the active README and roadmap.
- P1 then delivered `.sx` v1 and the pinned dual-view loader.
- P2a delivered a real Qwen3-1.7B `.sx` and a passing GPU layer-0 QKV test.

## Consequences

- `strix-hybrid` is the engine project again.
- The production path remains 0003.
- P0 negative results stay in the repository as design constraints.

## Revisit trigger

If the engine fails G2/G3 after a bounded effort, revisit whether it should return to archive status.
