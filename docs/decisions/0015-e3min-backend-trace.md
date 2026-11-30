# ADR-0015 — E3-min 后端选型与路由 trace 提取

**Date:** 2026-11-12
**Status:** accepted（2026-11-30 转正：附件 A 协议已由实测 trace 验证，见 §「落地结果」）

## Context

E1b 与 E2 的 "measured" 半边卡在同一件事上：**真路由器 trace**。合成 trace（zipf/hotset/uniform）已经把机制
（小专家→高命中）量清楚了，但母本 §6 口径纪律不许合成冒充实测。E3-min 的定义因此是"最小前向切片 +
trace 导出"，且必须复用现成资产：A 机（host-a）已有 llama.cpp-rocm 融合库与 llama-server 部署（8010/8020），
测试模型 olMoE 已在 `~/models/gguf/olmoe-e1/`。

## Options

1. **llama.cpp 子进程 + 自有 fork 的 trace 补丁**（llama.cpp-rocm 是我们自己的融合库）：
   在 MoE 构建路径（`build_moe_ffn` 一类）把每 token 的 top-k 专家 id/权重以 JSONL 落盘（env 开关，如 `MOE_TRACE=<file>`）。
   改动小、可控、不进上游；与 family "patch 提取法" 一致。
2. 纯 Python 复现路由（只跑 router 张量）：需要逐层 hidden state，llama.cpp C API 不暴露 → 要重实现整个前向，否决。
3. 换模型走支持专家输出的推理框架：偏离 E3 "TP=2 前的单机后端切片"目的，否决（保留为备选）。

## Decision

**选项 1。** `engine/backend/` 定为两级：
- `adapter`：模型/llama 运行时边界（本阶段实现 llama-cli 一次性生成为主，llama-server 常驻后续再议）；
- `trace`：**JSONL trace 协议**（本 ADR 附件 A 定义），`trace_stats` 把真 trace 变成 `gsq_rco.load_stats` 兼容的热度图，
  直接喂给已有的 cache/placement——真数据换入点只有一处，接口已存在。

未决（开工第一张任务卡 TASK-E3A 解决）：
- 当前 llama.cpp 版本里 MoE top-k 的宿主可见形态（图上张量名 / 计算位置），确定补丁落点；
- olMoE 在 llama.cpp-rocm 上的可跑性（gfx1151/vulkan 路径）与最大 trace 长度；
- trace 与引擎单元 uid 的映射函数按真实张量命名验证（合成件上已验证过映射逻辑本身）。

## 落地结果（2026-11-30，实测；三条"未决"逐条关闭）

**补丁落点。** 三个"未决"的实际答案与本草案的猜测不同，记在这里因为它们是实现约束的一部分：

1. **不能在算完整个图之后读中间张量**。路由张量在专家 GEMM 之后即被分配器复用：实测 45,886 行里有
   27,836 行出现负权重、16 行出现重复 expert id。
2. **`ggml_cpy` 到 `ggml_set_output` 的张量这条路会 abort**（`ggml-alloc.c:622
   GGML_ASSERT(buffer_id >= 0)`，发生在上下文创建阶段）。
3. **正解是调度器 eval callback**：`ask=true` 时登记节点 → 该 split 结束即同步 → `ask=false`
   把 ids/weights 拷到宿主缓冲。实测 0 负权重、0 重复 id、权重和 0.1248–0.968（中位 0.328）。

第四个坑不属于"读回"，但会静默丢层：**最后一层 MoE 被 `ggml_get_rows(cur, inp_out_ids)` 裁成输出行**
（olMoE 下 1778 token 的 ubatch 到第 15 层只剩 1 行）。按「行数 == ubatch 长度」判定会得到 15 层而不是 16 层；
必须用 `ubatch.output` 标志把裁剪后的行映射回 `token_pos`。

**开关名。** 环境变量 `MOE_TRACE=<file>`（`LLAMA_MOE_TRACE` 作别名）。未设置时 `enabled()` 立即返回，
不改路由、不改 kernel、不改调度、不额外同步。**设置了就会让调度器在每个登记的节点提前结束 split 并同步，
所以带 trace 的 build 的吞吐数字在本项目里一律不引用。**

**可跑性与规模（olMoE-1B-7B q4_k_m，`gfx1151`）。** 1778 prompt token + 1200 生成 token →
**45,855 条决策、16/16 层**（层 0–14 各 2977 个 `token_pos`，层 15 有 1200 个）；严格校验通过；
`build_hotness` 产出 3,072 个专家单元权重、0 个未知层/id；同参数三次运行（跨两次重建）逐字节一致
（gz sha256 `6a8f1be7…`）。

**协议本身没改**，但多了一条硬要求写进附件 A 的实现注释：dump 只能发生在 ubatch 结束时，
且必须用 `ubatch.output` 映射 `token_pos`——否则行数与层数都会静默错。

**数据存放。** 真 trace 不进任何 git 库（本 ADR 的 Consequences 已定），协议与小型抽样在库内。

## 追加（2026-12-01）：第二个模型、measured A/B 换入、以及一条负结果

**第二个模型。** 同一补丁在 `qwen4exp`（UD-IQ4_XS，48 层 × 512 专家）上直接可用——它挂在 `build_moe_ffn` 上，
不认模型名。实测 **21,277 行 / 48 层**（层 0–46 各 452 个 `token_pos`，层 47 为 33）、512 个专家 id 全部出现、
逐行 `top_k` 与条数一致；`build_hotness` 产出 **73,728** 个单元（48×512×3 投影）、未知层 0、越界 id 0；
分片算术 0+1186+37+1 = **1224** == `split.tensors.count`（ADR-0017 C2）。**未做照写**：这个模型没有第二份
独立复现件（olMoE 那边做过三次逐字节一致），也没有它的量化 A/B（那台机只有一条量化线）。

**measured A/B 换入（"measured 半边"的实际内容）。** `run_sim --trace-jsonl` 用 olMoE 那份 trace 回放，
六个预算 0.125/0.25/0.5/1/2/4 GiB：1 GiB **79.20%（q4_k_m）→ 92.89%（q2_k）**、2 GiB 98.42% → 98.99%、
4 GiB 两者 99.73% 且 **0 驱逐**；而在同"常驻字节占比"下两条量化线几乎重合（0.25 GiB **57.00% vs 57.11%**，
驱逐 471,750 vs 471,607）⇒ 位宽不改变路由，只改变"预算里能装多少条访问序列"。
报告逐行带 `trace_source=measured:olmoe-1b-7b-q4km.clean.jsonl`。表在 `engine/README.md`（E2 节）。

**负结果（它改变了 E2 的卖点，照写）。** 两个模型都近均匀路由：olMoE 的 top1 占比 **3.4–5.8%**、覆盖 90%
访问要 **54/64** 个专家；qwen4exp 的 top1 占比 **0.4–0.9%**、覆盖 90% 要 **439–444/512**
（均匀分布分别是 1.56% 与 0.20%，实测约均匀的 2–4.5 倍）。"少数热专家、小缓存高命中"在这两个 checkpoint 上
都不成立 ⇒ 专家缓存的价值只能记在字节账目与淘汰策略上，不能记在"抓住热专家"上。
逐层画像见 `e3/artifacts/moe-trace.md` §5/§9；本 ADR 不复制 64 行表格。

## Evidence

- cache/placement 的 `trace_source` 字段与 `load_stats` 接口（engine 代码，v0.4.0）；
- olMoE 非均匀性与 A/B 实测（engine/README E1 节）；
- host-a llama.cpp-rocm 部署记录（内网 docs/deployments）；
- **转正依据（2026-11-30，实测）**：附件 A 协议被 45,855 行真 trace 走通，`read_trace` 严格模式通过、
  `trace_stats` 产出 3,072 单元热度图、三次运行逐字节一致；measured A/B 已用该 trace 跑通
  （`run_sim --trace-jsonl`）。证据在内网笔记树（`e3/trace/`、`e3/artifacts/moe-trace.md`）。
- **第二条 trace（2026-12-01）**：`qwen4exp` 21,277 行 / 48 层 / 512 专家 / 73,728 单元，
  产物 `e3/trace/qwen4exp-udiq4xs.jsonl.gz`、逐层画像 `e3/state/r4-qwen4exp-stats3.txt`。

## Consequences

- 补丁进我们自己的 fork 库，不进上游；fork 的 CHANGELOG 按 family 规范同步。
- trace 文件是大体积数据：**不进任何 git 库**（内网 `~/agent-workspace/output/` 存管），库内只存协议与小型抽样（如要存样例，须 <100 KB 且无外部语料版权问题——olMoE 输出文本可公开口径待定）。

## Revisit trigger

llama.cpp 上游提供官方路由导出钩子；或 E4 需要跨机 trace（格式届时按兼容性扩展，token_pos → global_step）。

## 附件 A — trace JSONL 协议 v0（本协议随代码落定）

```json
{"v":0,"layer":5,"token_pos":137,"top_k":8,"experts":[{"id":42,"w":0.21},{"id":7,"w":0.13}],"n_experts":64}
```

`v` 协议版本；`layer` 引擎侧 0-based blk 编号；`token_pos` 单请求内 0-based；
`experts` 按选中序排列；`n_experts` 来自模型元数据。一行一次路由。校验器在 `engine/backend/trace.py`。

实现注释（v0 就定死的两条，实测踩过）：

1. 一行对应一次真实路由，取的是**被专家 GEMM 消费之前**的 ids/weights，且在
   `moe_random_routing`（benchmark-only）替换 ids 之前。
2. `token_pos` 必须来自 `ubatch.output` 的映射，不能按"行数 == ubatch token 数"推断：最后一层
   MoE 的输入会被 `ggml_get_rows(cur, inp_out_ids)` 裁成输出行，按行数推断会静默少一层。
3. 采样只读、不改语义：未设置开关时补丁不产生任何行为变化；设置时因额外同步，
   该 build 的吞吐不得用于任何性能结论。
