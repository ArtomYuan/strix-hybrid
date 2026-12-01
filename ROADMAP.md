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
enforcement point of [ADR 0011](docs/decisions/0011-drop-rocmfpx.md). Evidence table: [engine/README.md](engine/README.md)
— annotated **evidence missing** there, because the 2026-11-10 logs are not in this tree: that gate result is
recorded, not recomputable from `e3/`.

**Honest gap:** no GSQ-RCO checkpoint exists on the intranet today, so non-uniform quantization is verified
so far only with a synthetic checkpoint (16 expert units, 2 quant types, 688 128 B vs 1 114 112 B per
expert, 0.328–0.531 B/element). Re-run the gate on a real GSQ-RCO file when one is available; no code
change is needed for that.

## E1 — Placement Engine on one machine — E1a COMPLETE (2026-11-12), E1b measured half COMPLETE (2026-12-01)

**Artifacts:** delivered — `engine/core/placement/cache.py` (LRU byte-budget expert cache with hit/miss/
eviction/promotion counters, budget sweep) and `engine/loader/slabs.py` (mmap slab reader + invariance
assertion). CLI: `engine/cli/run_sim.py`.

**Gate (as written in this roadmap) has two legs:**

- **E1a — data invariance + measured budget/hit-rate on real files: COMPLETE.** On real olMoE checkpoints
  (4.21 GB q4_k_m, 2.56 GB q2_k; E0 gate PASS on both), expert slab sha256s are identical across tight
  and loose placement plans for all 3072 units, and the A/B sweep shows fixed-budget hit rate rising when
  expert bytes shrink. Non-uniform expert bytes inside a single real checkpoint: q4_k_m spread 1.458,
  q2_k 1.310. Tables: [engine/README.md](engine/README.md).
- **E1b — "moving a tensor group lower does not change output token-for-token": the measured half is
  COMPLETE, the output-identity half is not verified.** The A/B sweep no longer replays a synthetic
  trace: it replays a **real router trace** captured from the fork (45,855 decisions / 16 layers on
  olMoE q4_k_m; 21,277 decisions / 48 layers on qwen4exp), and every row carries
  `trace_source=measured:<file>`. What is *not* shown is the gate's own wording: this repository has no
  forward path of its own, so "output unchanged" is proven only one level down — expert slab bytes
  (3072 units) are identical under a tight and a loose plan. Stated here rather than implied.
  Measured A/B table (six budgets, both quant lines, methodology per row): [engine/README.md](engine/README.md).

## E2 — MoE expert cache on one machine — COMPLETE (measured, 2026-12-01)

**Artifacts:** per-expert residency driven by quant size; local expert cache.

**Gate:** at a fixed budget, smaller experts must raise cache hit rate measurably, with the budget, the
hit rate and the expert quant mix reported. **Met on a measured decision sequence** (same trace, the only
variable is per-expert bytes; q4_k_m 1,179,648–1,720,320 B, q2_k 688,128–901,120 B):

| budget | q4_k_m (bytes) | q2_k (bytes) | reading |
|--:|--:|--:|:--|
| 0.25 GiB | 57.00% | 57.11% | equal resident share ⇒ equal hit rate |
| 1 GiB | 79.20% | 92.89% | q2_k packs 68% more units |
| 2 GiB | 98.42% | 98.99% | plateau: working set exhausted |
| 4 GiB | 99.73% | 99.73% | both fit, 0 evictions |

Methodology, all six budgets and `trace_source` per row: [engine/README.md](engine/README.md).

**Negative result that shapes E4/E5:** both checkpoints route near-uniformly — top-1 expert share is
3.4–5.8% on olMoE and 0.4–0.9% on qwen4exp, and 90% of visits need 54/64 and 439–444/512 experts
respectively (uniform would be 1.56% and 0.20%). "A few hot experts, high hit rate on a small cache"
does not hold on either model, so the expert cache's value is byte accounting plus eviction policy,
not capturing a hot set.

## E3-min — minimal forward slice + real router trace — COMPLETE (2026-11-30)

**Artifacts:** `engine/backend/trace.py` (JSONL protocol v0, strict validation, per-layer profile,
`build_hotness`), `engine/backend/adapter.py` (runner contract), `engine/cli/trace_stats.py`
(`trace × model → hot.json + profile.md`, and the `trace_source=measured:*` entry point), plus the
fork-side `MOE_TRACE` patch (observe-only, `e3/patch/`, keep-out-of-git). Protocol:
[ADR 0015](docs/decisions/0015-e3min-backend-trace.md) appendix A.

**Gate:** two real traces, strictly validated, reproducible, and turned into placement input.
45,855 decisions / 16 layers (olMoE, three runs byte-identical) and 21,277 / 48 layers (qwen4exp,
512 experts, 73,728 units); `read_trace` strict pass; `build_hotness` maps every unit with zero unknown
layers and zero out-of-range ids. Measured A/B on top of the first trace: six budgets, two quant lines.
Numbers, methodology and evidence paths: [engine/README.md](engine/README.md).

**Not claimed:** trace-bearing builds synchronise per registered node, so their tokens/s are never
quoted; qwen4exp has one capture and no A/B (a single quant line exists on that box).

## E3 — TP=2 across two machines — NEGATIVE RESULT (2026-12-01): the value is capacity, not speed

**Artifacts:** `tools/runner/` (self-hosted runner, collectives as graph operators, `comm_pair`);
`tools/runner/tp-r3/apply_tp.py` (fork-side graph patch, v6…v25, idempotent, anchor-checked);
`tools/roce/` (dual-rail transport, see [ADR 0018](docs/decisions/0018-multirail-roce-transport.md)).

**Gate as written:** two-machine decode throughput beats single-machine offload by a stated margin.
**Verdict: not met. The speed line is stopped (`STOP_SPEED_LINE`), on eight separate binaries.**

The interconnect is not the reason: two independent 40G RoCE v2 rails, RDMA for the data plane, measured
**27.70–27.82 Gb/s per rail** (1 MiB and 8 MiB messages; 88% of the PCIe Gen3 x4 ceiling) and
**1.00–1.01 µs** small-message latency, byte-identical payloads on both ends (evidence:
`e3/artifacts/roce-bench.md`, `e3/artifacts/roce-lib.md`, `e3/artifacts/rpc-multirail.md`).

| round (rebuilt binary each time) | best correct arm | vs single machine |
|--:|:--|--:|
| 42 | `sentinel` | +21.64% |
| 43 | `moeshard` | +20.98% |
| 44 | `moeshard` | +22.13% |
| 45 | `sentinel` | +20.07% |
| 46 | `sentinel` | +19.74% |
| 47 | `sentinel` | +19.96% |
| 48 | `sgraph` | +20.14% |
| 49 | `sentinel` | **+19.72%** (best of the eight) |

Eight rounds of decomposition (which op costs what, one binary pair per round). Absolute numbers for the
last round, p50 ms/token: single machine **4.975**, best correct two-machine arm **5.956**, and the
fastest *correct* capacity arm `nff` **4.657** (−6.39%, i.e. the n_ff axis does beat one box).
Where the residual is **not**: the collective's own interior. Per-call instrumentation over 288 calls per
leg puts only **+140.4 µs/token = 8.8 µs/layer** of the `sentinel−nff` gap inside the collective callback,
against a whole-step **81.19 µs/layer** — **11% inside, 72 µs/layer outside and unlocated** (the scheduler
or the accelerator's response to the shard's shape; this instrument cannot see it). Evidence:
`e3/artifacts/r42-gates.md` … `r49-gates.md`, `e3/state/r49-timing.txt`, ADR 0018 addenda 39–46.

**What two machines buy, stated as capacity instead of speed** (same ledger, same run):

| form | bytes held / rank | share of model | device used |
|:--|--:|--:|--:|
| single machine | 4,211,730,432 | 100.000% | 4,299.2 MiB |
| expert shard (`nff` / `both`) | 2,261,379,072 | **53.692%** | **2,439.2 MiB** |
| expert shard + zero sentinel | 2,322,327,552 | 55.140% | 2,497.2 MiB |

Same per-rank device budget ⇒ roughly **7.3 GB of checkpoint per rank against 4.3 GB on one box**:
the two-machine form is not faster, it fits a bigger model. 53.692% is a **floor**, not a choice —
composing the two load-time shard axes needs four ranks (arithmetic, measured: `twoaxis` reaches 31.262%
and its logits sit at `rel ≈ 1.0`, i.e. each expert's FFN loses the half nobody holds).

**Unfinished and stated as such:** the 72 µs/layer outside the callback (no instrument locates it);
weighted mixed `ngl` ladders; a byte-level proof for the 2×2 four-rank form; long-generation legs on the
capacity arm. None of these reopen the speed line.

## E4 — EP with local-first routing

**Artifacts:** expert shards assigned so that local hits dominate; All-to-All only on a miss.

**Gate:** measured All-to-All traffic per request and the hit rate; the zero-communication baseline from
E2 must not regress.

**State: not started, and its premise moved.** E2's measured routing is near-uniform on both checkpoints,
so "local hits dominate" is not available from hotness alone; and E3 shows the two-rank shard's speed cost
is in the accelerator's response to the shard's shape, not in the collective. Any E4 work starts from the
capacity ledger above, not from a hit-rate promise.

## E5 (open) — dynamic load balancing, finer EP, backends beyond ggml

Only after E0-E4 gates hold. Nothing here is scheduled; each item needs its own ADR first.

## Where the 2026-10 lab plan went

The experiment-era roadmap (P0-P5, with the constraint measurements: NPU INT8 GEMM 7.72 TFLOPS vs GPU
46.18, single-core MAC 1.106, GEMM with DMA 0.431, NPU prefill 2125 vs GPU 7327 tok/s) is preserved
verbatim in the private archive branch `snapshot-2026-10`; see [ARCHIVE.md](ARCHIVE.md). The numbers that
still bind our design are already restated in ADR 0009-0013 and in `ARCHIVE.md`.

---

## Status board（2026-12-01，本板的更新规则见 AGENTS.md §1）

| 阶段 | 状态 | done_when 证据 |
|:--|:--|:--|
| E0 加载器 | COMPLETE | 6 真件 GATE PASS + 16 断言（engine/README 实测表） |
| E1a 缓存计量 + 字节不变性 | COMPLETE | 3072 单元双计划 sha256 全等；A/B 命中表（engine/README E1 节） |
| E1b token 级不变 + 真路由 trace | measured 半边 COMPLETE；output-identity 未验 | 真 trace 45,855 条 / 16 层 + 21,277 条 / 48 层；measured A/B 六预算（engine/README E3-min 节）；"输出逐 token 不变"只到 slab 字节级 |
| E2 专家缓存 | COMPLETE（measured） | 同 trace 固定预算：1 GiB 79.20% → 92.89%、2 GiB 98.42% → 98.99%（engine/README E2 节）；负结果：两个模型都近均匀路由 |
| E3-min 最小前向 + trace 捕获 | COMPLETE | 两条真 trace 严格校验 + 三次逐字节一致 + `build_hotness` 零未知层；ADR-0015 转 accepted |
| E3 TP=2 双机 | **负结果，速度线停止（`STOP_SPEED_LINE`）** | 八个二进制、最好仍慢 **+19.72%**；集合算子内部只占差距 **11%**；双机价值改写为容量：专家分片 **53.692%**、设备 **2,439.2 MiB** 对单机 **4,299.2 MiB** |
| E4 EP 本地优先 | NOT STARTED | 前提已变：近均匀路由 ⇒ 没有热专家可抓；E3 证明两 rank 的价在加速器形状上 |
| E5 动态均衡 / 更细 EP | NOT STARTED | — |

**下一条安全动作**：无待开工的手工步骤。E3 的速度线按判据停着（`STOP_SPEED_LINE`，重开需要新的判据或新的机器数），
容量线的入口写在交付说明里（内网笔记树 `e3/DELIVERY.md`「下一轮的三个入口」）。G12 的片源已齐：第 6 片以 engram 表发布、文件名不带分片后缀（勘误见 ADR-0017），6/6 在盘、张量合计 1043；
卡点因此从"缺片源"变成"247.57 GiB 装不进 124 GiB 单机"。
禁止重复运行：主库历史上任何 filter-repo / force-push（除非按 AGENTS.md §3.4 重新审批并复走 ADR 0014 闸门）。
