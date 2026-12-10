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

## E1 — Placement Engine on one machine — E1a COMPLETE (2026-11-12), E1b COMPLETE with a negative output-identity result (2026-12-06)

**Artifacts:** delivered — `engine/core/placement/cache.py` (LRU byte-budget expert cache with hit/miss/
eviction/promotion counters, budget sweep) and `engine/loader/slabs.py` (mmap slab reader + invariance
assertion). CLI: `engine/cli/run_sim.py`.

**Gate (as written in this roadmap) has two legs:**

- **E1a — data invariance + measured budget/hit-rate on real files: COMPLETE.** On real olMoE checkpoints
  (4.21 GB q4_k_m, 2.56 GB q2_k; E0 gate PASS on both), expert slab sha256s are identical across tight
  and loose placement plans for all 3072 units, and the A/B sweep shows fixed-budget hit rate rising when
  expert bytes shrink. Non-uniform expert bytes inside a single real checkpoint: q4_k_m spread 1.458,
  q2_k 1.310. Tables: [engine/README.md](engine/README.md).
- **E1b — "moving a tensor group lower does not change output token-for-token": measured half COMPLETE;
  output-identity now verified and the gate's wording does NOT hold.** The A/B sweep no longer replays a
  synthetic trace: it replays a **real router trace** (`trace_source=measured:<file>`). On the forward path
  (2026-12-06, `llama-server` sampler ids, 4,096 context, 256 greedy tokens), moving the expert weights of
  8 / 16 layers from the device buffer to the host buffer changes the sampled sequence: first divergence at
  token **75** (**175/256** positions differ) and token **44** (**197/256**), reproducible per arm. An arm
  that names the host buffer directly (`-ot …=ROCm_Host`) lands on the identical buffer, graph splits,
  ids and speed, so this build has no "weights on host, compute on device" configuration: the tier change
  and the compute-path change cannot be separated. What survives is E1a's byte invariance — **bytes equal
  does not imply tokens equal**. [ADR-0020](docs/decisions/0020-e1b-output-identity.md), evidence
  `e3/p-line/e1b/`, measured A/B table at [engine/README.md](engine/README.md).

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

**Caveat (2026-12-04): that negative result is not reproduced on valid data.** 58.2% of the 45,855
decisions (26,671 rows, the `token_pos` 0..1777 prefill region) were not router output: the capture read
`ggml_argsort_top_k()`'s view with a contiguous copy that ignores `nb[1]`, so in a multi-token ubatch
every block of 8 rows is one token's whole 64-entry argsort. Shape validation and three byte-identical
reruns all passed it. Cause and gap: [ADR-0015](docs/decisions/0015-e3min-backend-trace.md) 2026-12-04
addendum. Fixed and recaptured once on the same machine and prompt: prefill block-partition rate
**0/3458**, generation rows **1008/1008 byte-identical** to the old file, hottest expert **12.4%** of
prefill slots (uniform 1.56%). A second valid capture on English prose (same machine, same capture args)
gives **top-1 7.6%-12.1%** and **90% of visits needing 33-50 of 64 experts**, against the old file's
3.4%-5.8% and 54/64: "near-uniform" is not reproduced, while "no small hot set" still holds on prose.
The hit-rate table has now been recomputed on valid traces: at 0.125 GiB the q4_k_m byte hit rate is
**80.24%** on prose and **95.34%** on the number-word prompt (the old table said **0.85%**). The replay
order is the trace's "ubatch -> layer -> token", which is how prefill actually executes, so the high
numbers are not a replay-order artifact: E2's "no small hot set, the cache is only worth byte
accounting" has to be rewritten, which belongs to the P2 closure section. The hit-rate table above is a byte ledger and is not refuted; it just replays a sequence that is
58.2% unusable. New semantic gate: `engine.cli.trace_check`.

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

## E4 — EP with local-first routing — E4-a / E4-b MERGED, the local-first premise did not hold

**Artifacts:** expert shards assigned so that local hits dominate; All-to-All only on a miss.

**Gate:** measured All-to-All traffic per request and the hit rate; the zero-communication baseline from
E2 must not regress.

**What shipped (both merged):** E4-a (PR #16) exchanges the whole expert block after the FFN and picks by
slot ownership — `EP mode=1 merge_calls=256 merge_bytes=20709376 ndiff=0`, local hits 0.4877 / 0.5123,
device 4314.3 → **2454.3 MiB**. E4-b (PR #17) sends only the slots a rank owns — merge traffic
20,709,376 → **10,100,736 / 10,608,640 B**, `pad_bytes=0`, p50 **7.193 → 6.687 ms/token**. Both are
zero-float-op merges, so weighting and slot order are identical to one box.

**Known boundary, stated as measured:** EP vs the single-box reference is byte-identical up to a 160-token
prompt; at 320 tokens a stable small deviation appears (`max|Δlogits| = 0.2186`) because the graph shape
changes with batch size and so does reduction order. Generated ids stay identical and `ndiff = 0`
throughout. Not a bug, not located further.

**Why the local-first promise is gone:** E2's measured routing is near-uniform on both checkpoints, so
(2026-12-04: that measurement replayed a trace whose prefill region is 58.2% not router output — ADR-0015
addendum. On valid captures the top-1 share is 7.6%-12.5% and 90% of visits need 33-50 of 64 experts, so
"near-uniform" is wrong while "no small hot set" survives; the E4 verdict itself rests on the capacity
arithmetic below, not on this sentence.)
"local hits dominate" is not available from hotness alone; and the capacity arithmetic that motivated EP
does not close — the only checkpoint larger than one box is 265.8 GB (247.57 GiB) against 124 GiB per box
and 248 GiB for both, so two boxes cannot hold it either
（更正 2026-12-07：247.57 GiB 比 248 GiB 少 **0.43 GiB**，原文的不等式写反了；装不下的理由换成「这点余量
远不够 KV+compute —— 262k 处实测 39.1 GiB」，见 [ADR-0021](docs/decisions/0021-e5-dynamic-balancing-break-even.md)）。
Any further EP work starts from the capacity ledger above, not from a hit-rate promise.

## L — single-machine long context — COMPLETE (measured, 2026-12-03)

**Artifacts:** `engine/core/placement/kv.py` (per-layer KV accounting: full-attention layers, K-only
indexer cache, context-fixed recurrent state) and `engine/cli/kv_budget.py` (context sweep → bytes and
"does it fit").

**Gate:** at a declared long context, KV bytes per token must be predicted from GGUF metadata and confirmed
by measurement, and that context must actually run on one box with its cost stated.

**Gate result:** met. **30,976 B/token measured vs 30,720 predicted from metadata (0.83%)**; declared
context 262,144 is also the reachable ceiling on one 124 GiB UMA box (nine points, no OOM, GTT peak
73.7 GB of 128.8 GB, 51.3 GiB spare); generation p50 24.269 → 16.952 t/s from 8k → 128k; two runs of the
same prompt byte-identical; synthetic-haystack retrieval 24/24 on the easy variant, and **four of five
harder variants — the two-hop one fails, answering `NONE`** (the model treats "the value is in record B"
as a record without a code, so the break is in indirect reference, not in distance). The scalar formula
that produced the "96 KiB/token" figure overestimates by **3.2×** because it counts all 48 layers as full
attention and drops the indexer cache. Numbers, methodology and the list of things not claimed:
[engine/README.md](engine/README.md) KV section. Raw logs are in the internal notes tree.

**Not claimed:** synthetic filler and 90% fill (this proves "allocates and completes at `n_ctx`", not
"fills it"), three legs per point (permutation floor `p=0.10`, so medians only), one run per harder
retrieval variant (the two-hop failure refutes "lossless" but gives no failure rate), no KV quantisation,
no context beyond 262,144.

## P — single-machine performance line — P1 measured (2026-12-03)

**Goal:** 在 124 GiB UMA 的单机上把每 token 要搬的字节数往下压，让 256 GB/s 的总线接近吃满。判据、顺序与
预注册见 [ADR 0019](docs/decisions/0019-performance-line.md)；每条被否的线（TP=2、EP、跨机 PD）都在 E3/E4 段有实测。

**Artifacts:** `engine/core/placement/kv.py` 与 `engine/cli/kv_budget.py` 现在按 K/V **各自的缓存类型**记账
（块量化：q8_0 是 34 B/32 元素、q4_0 是 18 B/32，行不是整块就报错；indexer 那条 K-only 缓存跟着 K 的类型走）。

| 档 | 做什么 | 判据（不过就停，写负结果） | 状态 |
|:--|:--|:--|:--|
| P1 | KV 量化 `-ctk q8_0 -ctv q8_0`（再试 q4_0） | 262k 下 gen p50 **≥1.4×**；GTT 峰值降 **≥4 GB**；固定 prompt 256 token 与 f16 **逐 token id 一致** | **NOT MET**（速度与 id 都不过；内存只 q4_0 过） |
| P2 | 同 ubatch 内专家 id 去重 + 分组 | 先量去重率；batch 8 下 **≥+15%**；去重率 **<5%** 就放弃，预算给 P3 | **CLOSED（2026-12-04）**：去重率 78.44%（数字词）/ 55.76%（散文），真批复核 79.07%/55.88%，"<5%" 不触发；但派发侧换不到字节（大批已按专家分组、本线不产生 2–8 的批）⇒ 关闭、预算转 P3。见 ADR-0019 追加节 |
| P3 | CPU 并行：`--n-cpu-moe` 0→99 扫曲线 | 曲线有峰 ⇒ 已并行，只需调比例，判据 **+20%**；单调下降 ⇒ 要改派发顺序，工作量大一档 | **NOT MET（2026-12-04）**：20 点粗扫 + 低 N 三点细化，pp 与 tg 都**单调下降**（7.3k：pp −25.4%、tg −46.7% @16 层；29.4k：−14.7% / −45.2%），没有峰；GTT 每 2 层降 ≈460 MB、host RSS 等量上升（搬家不是省）。见 ADR-0019 的 P3 实测节 |
| P3-A 派发粒度 | batch-8 解码走按专家分组的路径 | 聚合 t/s 相对 `-np 8` 基线 **≥+15%** | **NOT MET（2026-12-05）**：强制小批走 MMQ 后 **422.38** 对 424.29 t/s（−0.45%），生成文本 sha256 一致 ⇒ 专家权重流量不是瓶颈 |
| P3-B 内存旋钮 | `-ncmoe` 腾出的 GTT 换长上下文高并发 | 能跑起来且聚合 t/s > 262k×np1 的 1.5× | **不立项（2026-12-05，判定已更正）**：`-c` 按槽平分，262k×np=8 实测 **38.94 GB**（不是 139 GB），装得下且余量三倍；并发不花额外内存 ⇒ 旋钮没有消费者。真正代价是每槽上下文变短（8 路只剩 32k/槽）。见 ADR-0019 的更正节 |
| P4 | 稀疏 KV | 不在本轮，改语义，单独立 ADR | NOT STARTED |

**中短上下文没有收益**（16,384，3 臂各一腿）：f16 23.491 t/s、q8_0 23.142、q4_0 23.497——这一档 KV 只占每步字节的
一小部分，量化换来的字节减少被注意力内核的解量化开销抵掉（q8_0 甚至慢 1.5%）。当时据此推测"增益要上下文变长才出现"，
262k 的结果否掉了这个推测：q8_0 越长的上下文越慢，q4_0 一路持平到 128k 才掉 6.6%。

**P1 gate result:** **速度判据不过。** 262k 下 gen p50 对同上下文的 f16 对照臂：q8_0 **0.667×**、q4_0 **0.934×**
（判据 ≥1.4×）；GTT 峰值降幅 q8_0 **3.20 GB**（不过）、q4_0 **5.22 GB**（过，判据 ≥4 GB）；逐 token id 两条臂
**都不过**——q8_0 从第 43 个 token 起与 f16 分歧（147/256 个位置不同），q4_0 的第一个采样就是 EOS
（详见 [ADR 0019](docs/decisions/0019-performance-line.md) 的 id 对照节）。按判据停在 P1，预算转 P2。
质量侧只测了 q4_0（唯一过内存判据的臂）：262k 的 H1–H5 **五档全 PASS**，H1/H2/H5 与 f16 逐字节相同；
H3（两跳）从 f16 的 FAIL 翻成 PASS，f16 + `-fa on` 对照腿仍是 FAIL 且与 `-fa off` 逐字节相同，所以翻转归因到 KV 量化（单次观测）。

**P1 的可用结论**：KV 量化在这台机器 + 这份构建上换到的是**内存**而不是速度——q4_0 在 262k 省 5.22 GB、
生成掉 6.6%，q8_0 省 3.20 GB 却掉 33%；而且省下来的内存不免费：两种位宽都改变了逐 token 输出。
中短上下文没有收益（8k/32k 两臂都在 0.97–1.00），越长的上下文 q8_0 越慢；KV 斜率还显示两条量化臂各多出
1,728 B/token 的上下文相关分配（未定位）。所以"用 KV 量化换更长上下文"这条得先证明解量化开销不随上下文放大、
且输出能守住，262k 的趋势说明它会放大。

### P2 入口实测（2026-12-04，有效复采）——去重率不低，但没有字节杠杆

- 旧 trace 的 prefill 段不可用：58.2% 的行（`token_pos` 0..1777）是回读缺陷的产物，全文件 B=8 去重率
  **22.68% 作废**。成因、修复与复采见 [ADR-0015](docs/decisions/0015-e3min-backend-trace.md) 的 2026-12-04 追加节。
- 修复后在同一台机器、同一 prompt、同一 `-b 2048` 下复采一次（1,778 token prompt + 64 token 生成）：
  `trace_check` 判定 **ok**（块分区 0/3458、零重复 0/3458、distinct 比 0.339）；生成段 **1008/1008 行**
  与旧件逐位相同，说明改的只是多 token ubatch 的回读。
- 有效去重率（`1 − Σdistinct / Σslots`，池化）：B=2 **35.61%** / B=4 **62.52%** / **B=8 78.44%** /
  B=16 87.74% / B=32 92.99%；分段 B=8 是 prefill **79.04%**、生成段 **62.57%**，生成段随分块相位落在
  60.68%–62.68%。独立均匀路由的几何下限（64 专家 × top_k 8 × 8 token）是 **34.4%**，
  所以"去重率 <5% 就放弃"这条**发不动**。
- 口径：数字词 prompt 退化，路由高度集中（层 0 prefill 最热专家占 1,757/14,224 = **12.4%**，均匀 1.56%）。
  换成英文散文 prompt 再采一条（同机、同参数，`trace_check=ok`）：B=8 去重率 **55.76%**（prefill 55.89%、
  生成段 51.38%），top-1 占 7.6%–12.1%、90% 覆盖 33–50/64 ⇒ **去重率不是那个退化 prompt 的产物**。
  再补一条：同一 prompt 用 `-ub 8` 采一次，prefill 就是 223 个**真的** 8-token ubatch，B=8 去重率 **55.88%**，
  与按连续 8 位重建的 55.89% 相差 0.01 个百分点；数字词 prompt 上同样核过一遍：真批 **79.07%**、重建 **79.04%**。
  （同一对复采里逐 token id 只有 70% 相同，但池化比率不动。）
- 派发侧：按 HIP 源码核过（`ggml-cuda/`）。专家 GEMM 走 `ggml_mul_mat_id(weights, cur, ids)`；
  **大批（prefill 的 1,778 token）走 MMQ 那条，`mm_ids_helper` 先把 ids 变成"按专家排序的紧凑 src1"，
  权重每个不同专家读一次**；小批（`ne2 ≤ MMVQ_MAX_BATCH_SIZE = 8`）走 `mul_mat_vec_q_moe`，按
  (槽位, token) 逐对取专家、跨 token 重复不合并；本机是 HIP，`ggml_cuda_should_use_mmq_few` 是返回 false 的
  空实现，所以 ≤8 的批拿不到按专家分组那条路。本线跑过的形状是 prefill 1,778（已分组）与解码 1（没有重复），
  去重在这两种形状上**没有字节增量**；1,778 token 的 ubatch 去重上限本来也是 `1 − 64/14,224 = 99.55%`。
  batch 8 的收益要先有 8 路并行解码，并动 MMVQ 的 per-slot 内核，属 kernel 层。
- **建议：P2 按"测得出、换不到"关闭，预算转 P3。** 若把判据改成"batch 8 下每批专家字节"，
  等于先要求做 8 路并行解码（服务形态），另立阶段。这一条属于判据改动，**要管理员签**
  ADR-0019 的追加节。

## E5 (open) — dynamic load balancing, finer EP, backends beyond ggml

Only after E0-E4 gates hold. Nothing here is scheduled; each item needs its own ADR first.

### E5-1 动态均衡 — NOT MET（2026-12-07，用既有实测算完 break-even，没起腿）

ADR-0012 的 revisit trigger 要的是「All-to-All 成本 < 它避免的驱逐成本」，那是比较、不是新实验，所以先用
已入库的 E2/E3/E4 数把它算完（[ADR-0021](docs/decisions/0021-e5-dynamic-balancing-break-even.md)，
证据 `e3/p-line/e5/`）。五条判据全部不过：

| 判据 | 数 | 读法 |
|:--|--:|:--|
| 全动态 EP 每 token 要搬 | **487.5 MB**（两轨 **70.2 ms**，单机一步的 **14.1×**） | 教科书形态出局 |
| E4-b 实测每 token 流量 | **39.5 KB** | 两者差 **12,356×** |
| 两 rank 本地命中份额 | **48.77 / 51.23**（偏差 1.23 pp） | 没有可均衡的余量 |
| 双机对单机 | **+34.4%**（E4-b p50）/ **+19.7%**（E3 最好臂） | 均衡补不上亏损 |
| 命中率 @0.125 GiB | **80.24% / 95.34%** | revisit trigger 不成立 |
| 最大 checkpoint vs 双机 | 247.57 GiB vs 248 GiB（余量 0.43 GiB，262k 要 39.1 GiB） | 容量侧也没有消费者 |

**E5-2（更细 EP）与 E5-3（换后端）仍不立项**：前者把四 rank 两轴组合修好也没有能装下的模型可跑
（`twoaxis` 的 logits `rel ≈ 1.0` 先留着），后者与 ADR-0016「base 留在 llama.cpp fork」冲突。
两条都要先有消费者与判据。

## S — 服务形态：双副本路由 + 文档级 KV 盘缓存（2026-12-07 起）

放置层在运行时被自己的实测关掉之后（ADR-0020 换 tier 改 id、ADR-0021 动态搬动无字节可省），
剩下能动的是**调度**：请求发给谁、算过的要不要再算。S1 把这两件接进了真实执行路径。

### S1 — 路由 + 盘缓存 — COMPLETE（2026-12-07）

**Artifacts:** `engine/serve/{upstream,kvstore,router}.py` + `engine/cli/serve.py` + 12 条单元测试；
[ADR-0022](docs/decisions/0022-serving-router-kvdisk.md)，证据 `e3/s-line/s1/`。

| 判据 | 实测 |
|:--|:--|
| 双副本聚合 ≥1.8× | **140.066 vs 70.195 t/s = 1.995×**（8 请求 × 256 token，两台各 1024 token） |
| 同文档二次请求只算新问题 | `prompt_n` **3,635 → 8**；`prompt_ms` **1,250.5 → 27.1**（1/46） |
| 缓存与冷重算逐 id 相同 | **16/16** |
| 单请求不回归 | 负载 p50 **9.14 s** vs 单机 **16.41 s**；单条服务本身 **0.374 s** |

**没测的一格**（写清楚）：长上下文双副本。两台只有 olMoE（`n_ctx_train` = 4,096），IQ4_XS 只在 host-a；
所以 2× 是在 ≤4k 上下文上量的，长上下文是结构性推断。

### S2 — 配置扫描 — NOT MET（2026-12-07）

同一模型只改 `-b/-ub`、`-lm`、`-fa`，在 7,300 与 117,914 token 上各扫一遍（[ADR-0023](docs/decisions/0023-s2-config-sweep.md)，
证据 `e3/s-line/s2/`）。

| 臂 | 8k | 128k |
|:--|--:|--:|
| A0 `-b 2048 -ub 512 -fa off -lm mmap` | 585.2 | 220.3 |
| A1 `-b 512` | 577.1（−1.4%） | 223.5（+1.5%） |
| A2 `-ub 2048` | 569.0（−2.8%） | **ROCm OOM** |
| A3 `-lm none` | 571.6（−2.3%） | **ROCm OOM** |
| A4 `-fa on` | 611.8（+4.5%） | **316.4（+43.6%）** |

CLI 复核：`-fa on` 在 128k 是 **1.579×**（198.2 → 313.0 t/s），但生成 id 从第 **9** 个 token 起分叉
（8k 是第 10 个）。C4 不过 ⇒ **NOT MET**：FA 只当"吞吐优先、允许换输出"的选项。

两条硬边界进了代码：`-ub 2048` 与 `-lm none` 在 ctx ≥117,914 会 abort，`engine/serve/planner.py` 直接拒绝；
`engine/cli/plan_run.py` 给 ctx 出行军 flag。顺带拆掉一个旧猜想——**批不是杠杆**（±1.5%），
P3 与 L4 的差距是模型不同，不是批。

### S3 — 多槽、前缀亲和、256K/512K — 4 条判据 3 过 3 负（2026-12-07）

目标是双机双副本下的高并发：256K 起步、512K 最好（[ADR-0024](docs/decisions/0024-serving-slots-and-256k.md)，
证据 `e3/s-line/s3/`）。

| 腿 | 结果 |
|:--|:--|
| 2 槽 × 256K | **PASS**：起得来，2 条并发完成，GTT 峰值 **95.27 GB** |
| 4 槽 × 128K | **PASS**：4 条并发完成，GTT 88.8 GB |
| 512K（RoPE） | **FAIL**：接受 `n_ctx_seq 524288 > n_ctx_train 262144` 后被内核 SIGKILL（OOM） |
| ngram 自投机 | **FAIL**：decode 0.92×（id 64/64 相同，机制安全但无收益） |
| 同机快车道 | **FAIL**：长预填期间短请求 43.3 s（拿到空槽也没用，GPU 被占） |

并发速度：`np=2` 每流 decode 是单槽的 **0.77×**、合计 **1.064×**；`np=4` 每流 0.3–0.6×、合计 1.26×。
**多槽买的是容量，不是吞吐。**

因此 router 改成按槽记账（`SlotPool` + `id_slot` 透传 + 按槽 restore/save），前缀复用在槽内做
（A7：`prompt_n 2175 → 11`，墙钟 4.39 → 0.54 s），快车道改成**跨机**优先（优先选没有长预填的后端）。
512K 从 planner 里显式拒绝，理由带实测。

### S4 — 跨机快车道、512K、槽池尺寸（2026-12-07）

[ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md)，证据 `e3/s-line/s4/`。

| 项 | 结果 |
|:--|:--|
| 同机 vs 跨机的短请求 | 同机 **43.3 s**（S3）→ 跨机 **0.060 s** |
| 512K（RoPE + `-fa on -ub 256`） | **起得来**，GTT **81.65 GB**，id 与 256K 不同 |
| 双机各 58,928 token 预填并行 | host-a 330 t/s / host-b 318 t/s，墙钟 **187.7 s** 对单机 **182.0 s**（**1.03×**） |
| 32K prompt + 期间短请求 | 长 80.4 s；短请求落另一台 **0.377 s** |

**最重要的一条**：槽池按请求大小配（`-c` = 需要的上下文），不要按模型上限配——58,928 token 的预填在池子
262,144 时把两台都弄死，`-c 65536` 就没事。planner 的档位已改为 4×64K / 4×128K / 2×256K / 1×512K(FA+RoPE)。

**没做到的**：235K 双机三次尝试（两次池子过大、一次被打断）没跑完，交付的是 59K（1.03×）——判据降级，不是满足。
**2026-12-08 补测：已满足**（`e3/b-line/`，ADR-0025 追加节）：两台各一条 235,885 token 请求同时发，
host-a **1286.8 s = 1.020×**、host-b **1224.4 s = 0.971×** 各自对单机基线 1261.3 s，GTT 峰值三腿都是 73.73 GB。
前提是 `-fa on`：`-fa off` 三次尝试都被内核 `global_oom` 杀（峰值 GTT 108.92 / 111.05 GB 对 122.9 GB managed、无 swap）。

### Q — 质量判据：`-fa on` 与 KV q8_0（2026-12-08）

S 线把「更快」做到 1.995×、1/46、0.060 s 之后，planner 门口还剩三条「更快但改 id」的路没人判。Q 线沿用
L6 的五档检索（H1–H5，235.9k token 语料）在**同一构建**上补两格：`-fa on`（隔离 FA）与 KV q8_0（隔离量化），
q4_0 引用 P1 不重跑。[ADR-0026](docs/decisions/0026-q-line-quality.md)，证据 `e3/q-line/`。

| 臂 | 配置 | 判定 |
|:--|:--|:--|
| Q0 | f16 + `-fa off`（同构建基线） | 4 过 1 负（H1/H2/H4/H5 PASS、H3 FAIL） |
| Q1 | f16 + `-fa on` | **过**，与 Q0 逐档相同 |
| Q2 | KV q8_0 + `-fa on` | **过**，与 Q0 逐档相同 |

15 腿全部 rc=0、无 VOID；三臂连 H3 的错法都一样（`A1: NONE`）。

速度侧一并量到：FA 在 235.9k 上预填 **1.94×**（106 → 206 t/s）、生成 **7.6×**（1.7 → 12.9 t/s）；
q8_0 对 f16+FA 预填不变、生成 **0.63×**——**q8_0 买内存不买速度，但也不拿质量换**。

一并量到的一条口径：L6 当时没传 `-fa`（用 build 默认 auto），本轮 Q1 的生成 12.9 t/s 与 L6 的
`gen_tps_p50` 对得上、Q0 的 1.7 t/s 差 7.6 倍——**L6 的「f16 基线」一直是 FA 生效的口径**。
这是本轮不沿用 L6 数字当基线的第二个理由（第一个是两份二进制不同）；判定没受影响，速度数不能混用。

### C — 容量：4 槽 × 256K 只有 FA 生效才装得下（2026-12-08）

Q 线留下的是容量：`planner` 最多 2 槽 × 256K（S3 A1，f16，GTT 95.27 GB）。4 槽 × 256K 要 1,048,576 token
的 KV 池，三条腿在 host-a 上各测一遍（[ADR-0027](docs/decisions/0027-four-slots-at-256k.md)，证据 `e3/c-line/`）。

| 腿 | 配置 | 结果 | GTT 峰值 |
|:--|:--|:--|--:|
| C1 | f16，`-fa off` | **起不来**：2 min 18 s 时 `cudaMalloc failed`，13,817.34 MiB 的 pp compute buffer 分不出去 | 111.88 GB（86.8%） |
| C2 | f16，`-fa on` | **起得来**，4 条并发全完成，4 槽 `n_ctx` 均 262,144 | **98.96 GB（76.8%）** |
| C3 | q8_0，`-fa on` | 起得来，4 条并发全完成 | 86.05 GB（66.8%） |

C2 四条 6,413 token 的请求墙钟合计 47.7 s，每流预填 261–507 t/s（单槽是 550）——多槽买容量不买吞吐，
与 ADR-0024 一致。**结论**：`planner` 增一档 `4 × 256K`（带 `-fa on`，挂 `--allow-output-change`）；
262,144 的默认档仍是 2 槽；q8_0 不引入——它多省 13 GB 却要付 37% 的 decode，而 f16+FA 已经装得下。


## Where the 2026-10 lab plan went

The experiment-era roadmap (P0-P5, with the constraint measurements: NPU INT8 GEMM 7.72 TFLOPS vs GPU
46.18, single-core MAC 1.106, GEMM with DMA 0.431, NPU prefill 2125 vs GPU 7327 tok/s) is preserved
verbatim in the private archive branch `snapshot-2026-10`; see [ARCHIVE.md](ARCHIVE.md). The numbers that
still bind our design are already restated in ADR 0009-0013 and in `ARCHIVE.md`.

---

## Status board（2026-12-04，本板的更新规则见 AGENTS.md §1）

| 阶段 | 状态 | done_when 证据 |
|:--|:--|:--|
| E0 加载器 | COMPLETE | 6 真件 GATE PASS + 16 断言（engine/README 实测表） |
| E1a 缓存计量 + 字节不变性 | COMPLETE | 3072 单元双计划 sha256 全等；A/B 命中表（engine/README E1 节） |
| E1b token 级不变 + 真路由 trace | measured 半边 COMPLETE；output-identity **已验，负结果**（2026-12-06）；trace 的 prefill 段已判定不可用（2026-12-04） | 真 trace 45,855 条 / 16 层 + 21,277 条 / 48 层；measured A/B 六预算（engine/README E3-min 节）。output-identity：`llama-server` sampler id、4,096 上下文、256 贪心 token，`-ncmoe 8/16` 首异第 **75 / 44** 个 token（**175 / 197** 个位置不同），同臂两腿逐 id 相同；`-ot …=ROCm_Host` 与 `-ncmoe 8` 在 buffer 账、graph splits、ids、速率四项全同 ⇒ 这个 build 没有「权重在 host、计算在设备」的配置，落点与计算路径不可分。ADR-0020、`e3/p-line/e1b/` |
| E2 专家缓存 | COMPLETE（measured，**结论已按有效数据重写**） | 命中率表在有效 trace 上重算：q4_k_m 0.125 GiB 散 **80.24%** / 数字词 **95.34%**（旧表 0.85%），0.25 GiB 95.13% / 95.49%；路由画像 top-1 **7.6%–12.5%**、90% 覆盖 **33–50/64** ⇒ "近均匀"撤掉、"没有小热集"在散文上仍成立、"缓存只值字节账目"改为"小预算就能抓住大部分访问"（engine/README E2 节末） |
| E3-min 最小前向 + trace 捕获 | COMPLETE | 两条真 trace 严格校验 + 三次逐字节一致 + `build_hotness` 零未知层；ADR-0015 转 accepted |
| E3 TP=2 双机 | **负结果，速度线停止（`STOP_SPEED_LINE`）** | 八个二进制、最好仍慢 **+19.72%**；集合算子内部只占差距 **11%**；双机价值改写为容量：专家分片 **53.692%**、设备 **2,439.2 MiB** 对单机 **4,299.2 MiB** |
| E4 EP 本地优先 | **E4-a / E4-b 已合并（PR #16 / #17）；"本地优先"前提不成立** | 合并后：`EP mode=1 merge_calls=256 merge_bytes=20709376 ndiff=0`、设备 4314.3 → 2454.3 MiB；E4-b 带宽 20,709,376 → 10,100,736 / 10,608,640 B、p50 7.193 → 6.687 ms/token。前提：近均匀路由 ⇒ 无热专家可抓；容量算术 265.8 GB（247.57 GiB）> 单机 124 GiB、也 > 双机 248 GiB |
| L 单机长上下文 | COMPLETE（measured） | KV 30,976 B/token 实测 vs 30,720 按层预测（0.83%）；声明 262,144 = 单机可达上限（9 点无 OOM，GTT 峰值 73.7 GB / 128.8 GB）；gen p50 24.269 → 16.952 t/s @ 8k→128k；两次逐字节相同；检索 24/24（engine/README KV 节） |
| P1 KV 量化 | **NOT MET（速度与 id 都不过）** | 262k gen p50 对 f16：q8_0 **0.667×**、q4_0 **0.934×**（判据 ≥1.4×）；GTT 峰值降 q8_0 3.20 GB、q4_0 **5.22 GB**（判据 ≥4 GB）；id 对照 q8_0 第 43 个 token 起分歧（147/256）、q4_0 首个采样即 EOS，CLI 文本四上下文都与 f16 不同。按判据停，预算转 P2 |
| P2 专家 id 去重 | **入口已量（2026-12-04）：去重率 78.44% @ B=8，判据待签** | 有效复采（`trace_check=ok`，块分区 0/3458、生成段 1008/1008 行与旧件逐位相同）：B=8 去重率全文件 **78.44%**、prefill **79.04%**、生成段 **62.57%**，几何下限 34.4% ⇒ "<5%" 不触发；但 `ggml_mul_mat_id` 已按专家归拢行、prefill 上限 99.55%、解码 ubatch=1 ⇒ 字节侧无杠杆。建议关闭转 P3，ADR-0019 追加节待管理员签 |
| E5 动态均衡 / 更细 EP | **E5-1 动态均衡 NOT MET（2026-12-07，算术收口）**；E5-2 / E5-3 未立项 | E5-1：全动态 487.5 MB/token（14.1× 单机一步）对 E4-b 实测 39.5 KB/token；两 rank 48.77/51.23；命中率 80.24%/95.34% ⇒ ADR-0012 的 trigger 不成立。ADR-0021、`e3/p-line/e5/` |
| S1 双副本路由 + 文档级 KV 盘缓存 | **COMPLETE（2026-12-07）** | 双副本 **140.066 vs 70.195 t/s = 1.995×**；同文档二次 `prompt_n` 3,635→8、`prompt_ms` 1,250.5→27.1（1/46）；缓存与冷重算 id **16/16**；负载 p50 9.14 vs 16.41 s。长上下文双副本**未测**（两台只有 olMoE，n_ctx_train 4,096）。ADR-0022、`e3/s-line/s1/` |
| S2 配置扫描（批 / 装载 / FA） | **NOT MET（2026-12-07）** | 只改 `-b/-ub`、`-lm`、`-fa`：批 ±1.5%、`-ub 2048` 与 `-lm none` 在 128k **ROCm OOM**、`-fa on` 在 128k **1.579×**（198.2→313.0 t/s）但 id 从第 9 个 token 分叉（8k 第 10 个）。拒绝规则与行军 flag 进了 `engine/serve/planner.py` + `engine/cli/plan_run.py`。ADR-0023、`e3/s-line/s2/` |
| S3 多槽 / 前缀亲和 / 256K/512K | **4 条判据 3 过 3 负（2026-12-07）** | 2 槽 ×256K **PASS**（GTT 95.27 GB）、4 槽 ×128K **PASS**、512K **OOM 起不来**、ngram 投机 0.92×、同机快车道 43.3 s。`np=2` 每流 decode **0.77×**、合计 **1.064×**：多槽买容量不买吞吐。router 改按槽记账 + 跨机快车道。ADR-0024、`e3/s-line/s3/` |
| S4 跨机快车道 / 512K / 槽池尺寸 | **3 过 1 已补（2026-12-08）** | 跨机短请求 **0.060 s**（同机 43.3 s）；512K 用 `-fa on` **起得来**（GTT 81.65 GB，id 变）；**槽池按请求配**（`-c 65536` 通过）。235K 双机 2026-12-08 补测满足：两台各 235,885 token 并行，**1.020× / 0.971×** 对单机 1261.3 s，GTT 均 73.73 GB（必须 `-fa on`，`-fa off` 被 OOM 杀三次）。档位按请求配已于 2026-12-08 在 planner 落地：默认一条请求一个槽，并发走 `--slots N`。ADR-0025（含 2026-12-08 追加节）、`e3/s-line/s4/`、`e3/b-line/` |
| Q 质量判据（`-fa on` / KV q8_0） | **COMPLETE（2026-12-08）：两臂都过** | 15 腿（Q0/Q1/Q2 × H1–H5）全部 rc=0：三臂都是 H1/H2/H4/H5 PASS、H3 FAIL，连错法相同（`A1: NONE`）。FA 在 235.9k 预填 **1.94×**、生成 **7.6×**；q8_0 对 f16+FA 预填不变、生成 0.63×。顺带更正：L6 的「f16 基线」是 FA 生效口径（生成 12.9 对 1.7 t/s）。ADR-0026、`e3/q-line/` |
| C 容量（4 槽 × 256K） | **COMPLETE（2026-12-08）：只有 FA 生效才装得下** | C1 f16+`-fa off` **起不来**（2 min 18 s，13,817.34 MiB 的 pp compute buffer `cudaMalloc failed`）；C2 f16+`-fa on` **起得来**（4 条并发全完成，GTT **98.96 GB**）；C3 q8_0+FA 86.05 GB 但不引入（多省 13 GB、少 37% decode）。`planner` 增 `4 × 256K` 档（`-fa on`，现需 `--slots 4 --allow-output-change`）；默认改为一条请求一个槽。ADR-0027、`e3/c-line/` |
| R4 4 槽经 router + 部署接缝 | **COMPLETE（2026-12-08）：四条判据全过，接缝落地** | 4 条 6,413 token 并发经 `engine/cli/serve.py`：4/4 完成、后端 4 槽各 `n_ctx` 262,144、`busy` 到 4、GTT 峰值 **98.96 GB**（与 C2 裸后端同值，前端无可量成本）；相同 prompt 四份也铺满 4 槽。部署配置改由 plan 驱动，启动时用后端 `/props` 核对 `total_slots`/`n_ctx`，不一致拒绝启动、不可达只警告。ADR-0028、`e3/router4/` |
| 双机双副本 · 长上下文 | **COMPLETE（2026-12-08）：ADR-0022 最后一个未测格子补上** | 两台各 1 槽 × 256K，8 条 31,933 token 并发：单机 **523.88 s** → 双机 **260.51 s = 2.011×**，两台各 4 条，p50 **163.76 s** 对 293.29 s；单条 235,885 token 两条 **1147.1 / 1137.9 s**（请求墙钟，不含装载）。256K 槽文件 **7.61 GB**、save **2.62 s**、同文档重问 **2.4 s / `prompt_n=4`**（1/482）。顺带修掉远端节点「删不掉文件却丢掉索引」的漏洞：超预算拒绝保存。ADR-0022 追加节、`e3/dual2/`、`e3/kvcache256/` |
| 流式转发 + 取消 | **COMPLETE（2026-12-09）：TTFT、心跳、取消三条都过** | 235K 经 router：TTFT **1148.5 s** 对后端自己的 `prompt_ms` 1,148,422 = **1.0001**；预填期间相邻帧最大间隔 **5.0 s**（`beat_s` 5；第一次测到 9.884 s，是心跳线程跳拍漏洞，修后重测）；2/4/8 条并发流对直连 **0.9954 / 1.0002 / 1.0093**，每档 N/N 完成；中途断开到槽回 0 **8.2 s**。ADR-0029、`e3/stream/`、`e3/stream2/` |
| 过载语义 | **COMPLETE（2026-12-09）** | `limits.queue_max`（默认 32）与 `queue_timeout_s`（默认 30 s）；队列满立即 503、等超时也 503，都带 `Retry-After`。**准入在写任何响应字节之前完成**，所以流式请求不会「200 之后被掐断」。`/stats` 加 `rejected_full` / `rejected_timeout`；148 个测试（+5 过载、+1 心跳跳拍） |
| CPU 线程数（`-t`） | **NOT A LEVER（2026-12-09）** | 31,933 token 单请求：默认 16 / `-t 8` / `-t 32` 预填 **511.83 / 506.03 / 505.00 t/s**（−1.13% / −1.33%）、生成 22.01 / 22.17 / 22.09 t/s、GTT 峰值逐字节相同 ⇒ `-ngl 99` 之后这件工作不吃 CPU 线程。证据 `e3/cputhreads/` |

**下一条安全动作**：P 线到此收口，**五条都没有杠杆**——P1（KV 量化换不到速度）、P2（去重换不到字节）、
P3（CPU 并行更慢）、P3-A（分组路径 −0.45%）、P3-B（旋钮不够大）。留下三条既有事实：
`-np` 并行 2.7×、`-ncmoe` 每层 ≈230–240 MB 的 GTT/RSS 对换、q4_0 KV 在 262k 省 5.22 GB。
要继续往前只有两条路，都要先有消费者与判据：给 server 加 `--override-kv` 解掉 4,096 的槽上下文封顶
（否则长上下文 × 并发这条路根本没量过）；或者先跑 profile 证明 MoE GEMM 在目标形状里占大头，再谈改内核。
E1b 的 output-identity 已在 2026-12-06 验掉：**换 tier 会改采样 token 序列**（ADR-0020），所以任何「把专家搬到
更低 tier、输出照旧」的推论都不成立。E5-1 动态均衡已在 2026-12-07 用既有实测算完（ADR-0021）：**不立项**；
E5-2 / E5-3 缺消费者，仍不立项。S1 已在 2026-12-07 落地：双副本 **1.995×**、同文档重问的 prefill **1/46**（ADR-0022）；S2 同一天扫完
（ADR-0023）：**批不是杠杆**，`-fa on` 在 128k 快 **1.579×** 但改 id ⇒ NOT MET。S3 同一天量完（ADR-0024）：
**2 槽 × 256K 可用、512K 起不来、多槽买容量不买吞吐**。下一格是跨机快车道与长上下文双副本——都要
先有第二份 IQ4_XS（host-b 现在只有 olMoE）。
Q 线已在 2026-12-08 跑完（ADR-0026）：`-fa on` 与 KV q8_0 在 262k 五档检索上都**不掉档**（与 f16 同判定），
顺带更正 L6 的基线是 FA 生效口径。C 线同一天量完容量（ADR-0027）：4 槽 × 256K **只有 FA 生效才装得下**
（f16 无 FA 起不来，q8_0 省 13 GB 但要付 37% 的 decode），`planner` 已增该档并挂在 `--allow-output-change` 之后。
B 线 2026-12-08 把 S4 的最后一格补上：235K 双机并行 **1.020× / 0.971×**（两台互不拖累），
代价是必须 `-fa on`——`-fa off` 在这台 124 GiB、无 swap 的机上会被内核 OOM 杀掉。
「槽池按请求配」已在 2026-12-08 补完（ADR-0025 追加节）：`slot_plan` 默认一条请求一个槽，
235,885 的池从 524,288 收到 262,144，`4 × 256K` 改需 `--slots 4`。**但这不解 235K**：
B0-1 的 `-np 1 -c 262144 -fa off` 已经被 OOM 杀过，长上下文 `-fa off` 的约束是 ~13.5 GiB
的 pp compute buffer（C1 与 B0-1 同一个数），下一格要量的是 `-ub` 能不能把它压下来。
禁止重复运行：主库历史上任何 filter-repo / force-push（除非按 AGENTS.md §3.4 重新审批并复走 ADR 0014 闸门）。
双机双副本在长上下文上已在 2026-12-08 量完（ADR-0022 追加节）：2.011×、235K 两条分到两台、
256K 缓存 save 2.62 s 换 19.2 min 预填。**流式转发与过载语义已在 2026-12-09 落地**（ADR-0029）：
235K 的 TTFT 等于预填时间（比值 1.0001）、预填期间最长静默 5.0 s、取消 8.2 s 停住后端、
2/4/8 条并发流经 router 的开销 ≤0.93%。所以「剩下的不是测量」这句话要改：剩下的三件事**都要先有判据**
——**真实负载**（混合长度、长跑、p99，前提是客户端与 SLO）、**512K 的消费者**（`-fa on` 下起得来，
但 pp compute buffer 那份代价换谁的什么需求，仍无答案）、**每箱多槽挑档**（1 槽买吞吐、4 槽买容量，
口径已写在 `engine/README`，但还没按真实请求形状选过档）。

**混合长度已量（2026-12-10，ADR-0029 追加节，证据 `e3/loadmix/`）**：24 条三档请求（2–235K token，621K 合计）
一次性全发、全流式，双机 **1388.4 s** 对单机 **2042.0 s = 1.471×**。两臂预填速率一致，**第二台只压排队**；
单条 235K 自身 1134 秒不可拆，墙钟下限由最长那条决定。所以「真实负载」这一格从"要量"变成**已量一半**：
长度维度过关，还缺的是**长跑**（同一负载重复若干轮，看 GTT/温度/缓存是否漂移）与**客户端 SLO**
（p99 该定多少）。同时量出一个默认值的错：40 条过载时 **30 次 503 全是等待超时**、`queue_max` 从未触顶，
而 235K 那条自己也被 30 s 杀掉——`queue_timeout_s` 要按最长预填时间定，改默认值仍待有客户端形状再定。











