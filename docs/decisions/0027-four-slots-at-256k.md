# ADR-0027 — C 线：4 槽 × 256K 只有 FA 生效才装得下

**Date:** 2026-12-08
**Status:** accepted（PR #42 已合并；判据写于起腿之前，见 `e3/c-line/preregistration.md`，结果见 §实测）

## Context

ADR-0026 答完「`-fa on` 与 KV q8_0 不掉检索质量」，容量那格还空着：`planner` 最多 **2 槽 × 256K**
（ADR-0024 的 S3 A1，f16，GTT 峰值 95.27 GB）。4 槽 × 256K 的 KV 池是它的两倍（1,048,576 token），
字节账上应该进得去，但没有测过。ADR-0026 §Revisit trigger 把这条点名留给下一轮。

## Options

1. `4 × 256K` + f16 + `-fa off`：不改采样 id，代价是 1M token 的全注意力缓冲。
2. `4 × 256K` + f16 + `-fa on`：同样不改 KV 宽度，但 FA 改 id（ADR-0023），要挂 `--allow-output-change`。
3. `4 × 256K` + KV q8_0 + `-fa on`：内存最省，但 q8_0 的 decode 只有 0.63×（ADR-0026）。

## Decision

**采用 2**：`planner` 增加一档 `4 × 256K`（带 `-fa on`），挂在 `--allow-output-change` 之后；
262,144 token 的默认档仍是 2 槽（不改 id）。q8_0 档不引入。

选它的理由只有一条：选项 1 起不来，选项 3 能起但要多付 37% 的 decode，而选项 2 已经装得下。

## 实测

三条腿在 host-a 上串行，同日同一构建（`b1-79c69f4`），`-np 4 --kv-unified-per-slot 262144`
（KV 池 = 4 × 262,144 = 1,048,576 token），天花板 `mem_info_gtt_total` = 128,849,018,880 B。
GTT 0.2 s 一轮采样，从起服务之前一直采到 4 条请求结束。

| 腿 | 配置 | 结果 | GTT 峰值 |
|:--|:--|:--|--:|
| C1 | f16，`-fa off` | **起不来**：2 min 18 s 时 `cudaMalloc failed: out of memory`，要的是 13,817.34 MiB 的 pp compute buffer → `failed to allocate compute pp buffers` | 111.88 GB（86.8%） |
| C2 | f16，`-fa on` | **起得来**，4 条并发请求全完成，4 个槽的 `n_ctx` 都是 262,144 | **98.96 GB（76.8%）** |
| C3 | q8_0，`-fa on` | 起得来，4 条并发全完成 | 86.05 GB（66.8%） |

C2 的并发形状（4 条互不相同的 6,413 token prompt × 64 token）：

| 请求 | prompt_n | 预填 | 生成 | wall |
|:--|--:|--:|--:|--:|
| B1 | 6,413 | 383 t/s | 64 token | 47.2 s |
| B2 | 6,413 | 261 t/s | 41 token | 45.5 s |
| B3 | 6,413 | 507 t/s | 64 token | 47.7 s |
| B4 | 6,413 | 311 t/s | 64 token | 47.6 s |

四条合计墙钟 47.7 s，每流预填从单槽的 550 t/s 掉到 261–507 t/s——与 ADR-0024 的
「多槽买容量不买吞吐」一致（`np=4` 每流 decode 0.3–0.6×、合计 1.26×）。

**读法**：C1 不是"慢"，是 pp compute buffer 分配失败；KV 池本身在 111.88 GB 时是装进去了的。
FA 把这块缓冲压到能放下，代价是改采样 id。

## Consequences

- `engine/serve/planner.py`：`SLOT_PLANS` 在 `2 × 256K` 之前插入 `SlotPlan(4, 262_144, fa="on")`；
  `slot_plan(ctx, allow_output_change=False)` 先找**不改 id** 的计划，都装不下时才回落到改 id 的那档
  （512K 的 RoPE 分支靠这条继续工作）。不传参数的老调用行为不变。
- `engine/cli/plan_run.py`：把 `--allow-output-change` 透给 `slot_plan`；`--ctx 262144` 仍出 `-np 2`，
  加了 flag 才出 `-np 4 … -fa on`。
- 同机同时驻留的 256K 请求从 2 条变 4 条；短请求仍是 4 × 64K（池子按请求配，ADR-0025）。
- q8_0 的 86.05 GB 记在这里：哪天要 5 条以上的 256K，那是它唯一的入场理由，不是现在。

## Not claimed

不声称 8 槽 × 128K；不声称 512K / RoPE 的容量（S3 已记 OOM）；不声称 host-b；不声称真实负载下的吞吐
（只测了 4 条并发 × 64 token 的形状）；不声称 q8_0 在 4 槽下的质量（引用 ADR-0026 的 262k 五档结果，
那是 2 槽的配置）。

## Revisit trigger

- 需要超过 4 条并发的 256K 时：用 C3 的 q8_0（86.05 GB，还剩 ~43 GB 余量）先量 5–6 槽。
- 需要 512K 时：先解决 pp compute buffer（S3 的 `-fa off` 与 C1 死在同一处）。
- 换构建或换模型时：C1 的 OOM 与 C2 的 98.96 GB 都要重测，别搬运。
