# 0003 — Production path: `strix.cpp` + Ryzen AI sidecar

- Date: 2026-10-22
- Status: accepted
- Owner: 赛希

## Context

`strix-hybrid` could not yet run NPU prefill with KV handoff. The production workload (local agent, coding, long context) needed a stable path now.

The NPU had a real advantage only for BERT-class embedding and rerank, not for LLM prefill or decode.

## Options

### A. Wait for `strix-hybrid` to mature

Keep production on the GPU-only engine until the hybrid engine works.

### B. Two independent services

- `strix.cpp`: GPU LLM prefill/decode with ROCmFPX.
- Ryzen AI: NPU BERT embedding / rerank / vision encoder.
- Interaction over HTTP/queue; no shared KV, no shared weights, no shared graph.

### C. Use Ryzen AI for the main LLM

Rejected: NPU prefill is about 29% of GPU and decode about 24%.

## Decision

Adopt **B**.

`strix-hybrid` remains a separate engine project; it is not the production path until it passes its own gates.

## Evidence

- NPU Llama-3.2-1B: 2125 tok/s prefill vs GPU 7327.
- BERT bge-small: NPU 5.96 ms vs CPU 10.05 ms.
- NPU decode 49.5 tok/s vs GPU 210 tok/s.

## Consequences

- Production keeps the proven GPU path.
- The NPU is used where it wins: embedding, rerank, vision, background indexing.
- `strix-hybrid` is not forced to justify itself as the production engine.

## Revisit trigger

If `strix-hybrid` passes G2/G3 and shows better SLO goodput at concurrency 4–8, revisit whether it becomes a production option.
