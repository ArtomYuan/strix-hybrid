# strix-hybrid Roadmap

**Goal:** a standalone scheduling engine — placement, parallelism and quantization-aware loading are ours;
kernels and device backends are delegated to ggml / llama.cpp and stay replaceable.

**Shape:**

```text
Placement Engine          per expert / per tensor: quant type, byte size, hotness -> VRAM | RAM | SSD
Hybrid Parallel Scheduler MLA + attention on TP=2 across two machines (AllReduce)
                          MoE experts on EP, local expert cache first, All-to-All only on a miss
GSQ-RCO-Aware Loader      GGUF tensor-by-tensor quant type and size, handed to the Placement Engine
Compute backend           ggml/llama.cpp adapters, replaceable, never on the critical path of our design
```

**Rule:** every phase ends with an artifact and a measurable gate. Numbers without a stated methodology
count as unverified (lab rule, carried over: [docs/LESSONS.md](docs/LESSONS.md)).

**Non-goals for v1:** NPU (see [ADR 0009](docs/decisions/0009-npu-off-v1-critical-path.md)), fully dynamic
fine-grained EP ([ADR 0012](docs/decisions/0012-two-box-ep-zero-comm-sharding.md)), ROCmFPX
([ADR 0011](docs/decisions/0011-drop-rocmfpx.md)), any change inside Strata
([ADR 0013](docs/decisions/0013-not-on-strata.md)).

## E0 — GSQ-RCO loading on one machine — COMPLETE (2026-11-10)

**Artifacts:** `engine/loader/` parses every GGUF tensor's quant type and size; placement decisions are
logged as data, not baked in.

**Gate:** the same checkpoint on one box produces a placement table whose predicted byte totals match
the file exactly (per-tensor, no rounding fudge).

**Gate result:** passed. Unit tests (16) OK on py3.12 and py3.14; the gate passed on 6 real files
(66 MB → 4.06 GB: `bge-small f16`, `Qwen3-Embedding bf16`, `Qwen3-1.7B f16`, `jina-reranker bf16`,
`mmproj bf16`, and a 0-tensor `ggml-vocab` file). Files carrying custom tensor types are refused with an
explicit error instead of being mis-sized — measured on a ROCmFPX checkpoint (type id 101), which is the
enforcement point of [ADR 0011](docs/decisions/0011-drop-rocmfpx.md). Evidence table: [engine/README.md](engine/README.md).

**Honest gap:** no GSQ-RCO checkpoint exists on the intranet today, so non-uniform quantization is verified
so far only with a synthetic checkpoint (16 expert units, 2 quant types, 688 128 B vs 1 114 112 B per
expert, 0.328–0.531 B/element). Re-run the gate on a real GSQ-RCO file when one is available; no code
change is needed for that.

## E1 — Placement Engine on one machine — E1a COMPLETE (2026-11-12), E1b gated on E3

**Artifacts:** delivered — `engine/core/placement/cache.py` (LRU byte-budget expert cache with hit/miss/
eviction/promotion counters, budget sweep) and `engine/loader/slabs.py` (mmap slab reader + invariance
assertion). CLI: `engine/cli/run_sim.py`.

**Gate (as written in this roadmap) has two legs:**

- **E1a — data invariance + measured budget/hit-rate on real files: COMPLETE.** On real olMoE checkpoints
  (4.21 GB q4_k_m, 2.56 GB q2_k; E0 gate PASS on both), expert slab sha256s are identical across tight
  and loose placement plans for all 3072 units, and the A/B sweep shows fixed-budget hit rate rising when
  expert bytes shrink (zipf 0.25 GiB: 57.04% → 64.70%; uniform 2 GiB: 48.00% → 64.46%; hotset 0.25 GiB:
  26.27% → 42.75%). Non-uniform expert bytes inside a single real checkpoint: q4_k_m spread 1.458,
  q2_k 1.310. Tables: [engine/README.md](engine/README.md).
- **E1b — "moving a tensor group lower does not change output token-for-token": NOT YET VERIFIABLE.**
  It needs a forward path; scheduled as part of E3's gate (first ggml-backed single-box slice), at which
  point real router traces replace the synthetic zipf/hotset/uniform traces here.

Until E1b runs, every hit-rate number in this repository carries `trace_source=synthetic:*` — stated in
each report row, never implicit.

## E2 — MoE expert cache on one machine

**Artifacts:** per-expert residency driven by quant size; local expert cache.

**Gate:** the lab's low-bit result has to show up as an engineering number: at a fixed budget, smaller
experts must raise cache hit rate measurably (report the budget, the hit rate and the expert quant mix).

## E3 — TP=2 for MLA / attention across two machines

**Artifacts:** fixed TP=2 AllReduce path, no dynamic rebalancing.

**Gate:** two-machine decode throughput beats single-machine offload by a stated margin; report tokens/s
with the interconnect and the AllReduce size stated.

## E4 — EP with local-first routing

**Artifacts:** expert shards assigned so that local hits dominate; All-to-All only on a miss.

**Gate:** measured All-to-All traffic per request and the hit rate; the zero-communication baseline from
E2 must not regress.

## E5 (open) — dynamic load balancing, finer EP, backends beyond ggml

Only after E0-E4 gates hold. Nothing here is scheduled; each item needs its own ADR first.

## Where the 2026-10 lab plan went

The experiment-era roadmap (P0-P5, with the constraint measurements: NPU INT8 GEMM 7.72 TFLOPS vs GPU
46.18, single-core MAC 1.106, GEMM with DMA 0.431, NPU prefill 2125 vs GPU 7327 tok/s) is preserved
verbatim in the private archive branch `snapshot-2026-10`; see [ARCHIVE.md](ARCHIVE.md). The numbers that
still bind our design are already restated in ADR 0009-0013 and in `ARCHIVE.md`.

---

## Status board（2026-11-12，本板的更新规则见 AGENTS.md §1）

| 阶段 | 状态 | done_when 证据 |
|:--|:--|:--|
| E0 加载器 | COMPLETE | 6 真件 GATE PASS + 16 断言（engine/README 实测表） |
| E1a 缓存计量 + 字节不变性 | COMPLETE | 3072 单元双计划 sha256 全等；A/B 命中表（engine/README E1 节） |
| E1b token 级不变 + 真路由 trace | BLOCKED-ON-E3 | 需要前向后端 |
| E2 专家缓存 | IN PROGRESS | 机制数字已有（合成 trace 口径已标注），"measured" 半边等 E1b |
| E3 TP=2 | NOT STARTED | — |
| E4 EP 本地优先 | NOT STARTED | — |

**下一条安全动作**：E3-min 开工 = `.tasks/TASK-001.md`（fork 侧 trace 捕获；消费端与协议已就绪：`engine/backend/trace.py` + `engine/cli/trace_stats.py` + ADR-0015 草案）——待管理员指令开工。
禁止重复运行：主库历史上任何 filter-repo / force-push（除非按 AGENTS.md §3.4 重新审批并复走 ADR 0014 闸门）。
