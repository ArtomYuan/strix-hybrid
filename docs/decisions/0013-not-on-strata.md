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

## 2026-12-10 追加：Strata 不只有分层，它有一整套下层

上面的 Context 把 Strata 定性为"设计中心是单机内资源分层（tiering）的引擎"。2026-12-10 在 395-A 上
按现场核对，**这句话只描述了它的中层**。原文的决策（内核委托、可替换）不变，但理由的适用范围要收窄。

**它的下层是实物：**

- 构建树里是它自己编的 `libstrata_prefill.a`、`libstrata_kernels.a`、`libstrata_dsv41_kernels.a`、
  `libstrata_core.a`，以及 `strata_prefill` / `strata-dequant` / `strata-device` / `strata-gguf` 目标；
  `_deps/strata_llamacpp-src` 说明 llama.cpp 是**被 vendor 的依赖**，不是引擎本体。
- kernel 符号：`block_scores_multi_kernel`（KV 分块打分）、`qsa_gate_apply_f32_kernel`（稀疏 gate）、
  `QsaAttnPools`、`decode_attn_i8_split_kernel`（int8 KV 的 split-K 解码）、`window_ids_kernel`。
- 运行日志自报：`prefill gemm: hipBLASLt tuning enabled (90 rows, gfx1151)`、
  `QSA layers: norm + rope in one pass on, attention gate in the attention epilogue on`。
- 配置面：`--pack`（自有权重格式）、`--expert-profile`（专家热度先验）、`--prefill 16384`、`--kv int8`。

**同机、同权重、同一批 prompt 的实测**（证据 `e3/strata/`）：

| 预填长度 | 我们（llama.cpp，`-fa on`） | Strata |
|:--|--:|--:|
| 32K | 524.7 t/s | 1130.8 t/s |
| 128K | 303.5 t/s | 1192.6 t/s |
| 187K | ~260 t/s（拟合外推） | 1148.7 t/s |
| 235K（L6 语料） | 206.1 t/s | 979–1067 t/s |

把我们的累积曲线拟合成 `1/rate = a + b·position`：a = 1.41 ms/token、b = 2.9e-5 ms/token，235K 处
位置项占 79%。Strata 的曲线基本不随长度衰减。所以差距拆成两块，**两块都在下层**：

| 差距成分 | 倍数 | 来源 |
|:--|--:|:--|
| 位置 0 的底价（1.41 vs ≤0.85 ms/token） | 1.66× | 权重格式 + 算子融合 + GEMM 效率 |
| 随位置增长项（235K 时 5.43 vs ≈0） | ~2.8× | 块稀疏 attention + int8 KV |

我们这边可调的旋钮已经量完：`-ub` 放大 4× 只 +3.7%、int8 KV −0.6%、`GGML_CUDA_FORCE_CUBLAS=ON`
−41%。而且 llama.cpp 在本机**已经在用 256B WMMA**（`hip.h` 对 `__GFX11__` 定义 `RDNA3` →
`AMD_WMMA_256B_AVAILABLE`），所以"换用矩阵核心"不是一条可走的增量路。

**附带一条质量观测（单次，不作结论）**：L6 的两跳档（H3）上，我们的稠密路径三次都答 `A1: NONE`，
Strata 在 int8 与 fp16 KV 两种配置下都答对 `DMSA-2347`。所以差异不在 KV 精度，指向 attention 结构本身。

**这改变了什么：**

- 决策不变：内核仍委托、仍可替换，我们仍不做整套引擎。
- 但"我们加的价值是调度与记账，不是内核"这句话**只在同机同模型的下层不掉队时成立**。当预填差 4.75×，
  调度层的优化买不到这部分——它不是同一层的竞争。
- 若将来要补这一层，切口是**预填路径**（权重打包 + GEMM + attention），不是重写整个引擎；判据应先做
  单层微基准（hipBLASLt 在同形状上能否到 llama.cpp 的 2×），而不是先写代码。

**同日 Stage 0 微基准的结果（证据 `e3/strata/bench_gemm.cpp`）**：在模型真实形状上跑 rocBLAS fp16 GEMM
（M=20480 对应 10 个专家合并的行），六个形状 24.19–43.06 TFLOPS，合计 **32.02 TFLOPS**；折算每层
2048-token 块的 GEMM 时间 8.762 ms，即 **0.205 ms/token、4,870 t/s 的上限**。

| | 每 token | 等效 t/s | 占 GEMM 上限 |
|:--|--:|--:|--:|
| rocBLAS fp16（上限） | 0.205 ms | 4,870 | 100% |
| Strata | ~0.85 ms | ~1,200 | 24% |
| 我们（llama.cpp MMQ） | 1.41 ms | 707 | **14.5%** |

这条把"值不值得补下层"从判断变成了数字：**llama.cpp 只用到这块核显 GEMM 能力的 14.5%**。上限不等于
可达——反量化（10/512 专家的 fp16 暂存约 6.9 GB/块）、MoE gather/scatter、以及长上下文的 attention 都要
扣掉；保守目标 2,000–2,400 t/s（3–3.4×），长上下文还需要 int8 KV 与稀疏 attention 才够。
