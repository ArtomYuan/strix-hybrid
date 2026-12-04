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

## 追加（2026-12-04）：形状校验的缺口——多 token ubatch 的 ids 回读

**本节更正上文。** 上面「负结果（它改变了 E2 的卖点）」一段的 olMoE 数字（top1 3.4–5.8%、90%@54/64、
top-1 占比约均匀的 2–4.5 倍）来自有缺陷的 prefill 段；有效复采上的对应值是 top-1 7.6%–12.5%、
90%@33–50/64。qwen4exp 那一半同样早于修复（见本节末）。

**发现。** 性能线 P2 入口要量"同 ubatch 内专家 id 去重率"，用 `olmoe-1b-7b-q4km.clean.jsonl.gz`
一算就看到异常：prefill 段（`token_pos` 0..1777，1,778 行/层，占 45,855 行的 **58.2%**）在层 0–14
**每一层**都是"每 8 连续行恰好把全部 64 个专家各用一次"，全层槽位计数 **222/223**（均匀期望 222.25，
真实 top-8 路由在这规模下的标准差是 14.8）。真实路由出这个分布的概率可以当 0；同文件的生成段计数
1/940、相邻行共享 1–4 个专家，完全正常。

**成因（已定位到源码）。** `ggml_argsort_top_k()` 返回的是完整 argsort 的**视图**：

```c
result = ggml_argsort(ctx, a, GGML_SORT_ORDER_DESC);                        // [n_expert, n_tokens]
result = ggml_view_4d(ctx, result, k, ne1, ne2, ne3,
                      result->nb[1], result->nb[2], result->nb[3], 0);      // ne[0] = k, nb[1] 仍是 n_expert*4
```

本附件 A 的采集侧按连续字节回读：

```c
ggml_backend_tensor_get(t, host_sel, 0, n_expert_used * n_tokens * sizeof(int32_t));
```

ggml 的 `ne[0]` 是最快维，一个 token 的 64 条 rank 因此连续。连续拷贝等于把"每 64 个 int = 一个
token 的完整 argsort"当成"每 8 个 int = 一个 token"来切：每 8 行恰好用完 64 个 id，每块第 0 行是
该 token 的真 top-8，其余行是同一个 token 的 rank 8..63 配上别的 token 的权重（权重张量连续，所以
每行权重看起来都像真的）。**n_tokens = 1 时两者恰好一致**，所以单 token ubatch 一直是好的，
"行数 == token 数"这一层的校验也一直是绿的。

**这不是新坑。** [ADR-0018](0018-multirail-roce-transport.md) 附录 36/39 在 TP 侧的同族仪器上记过
同一条（`TP_SHARD_DBG` 的 rows ≥ 1 被读成 token 0 的 argsort 行中段，"row 0 是对的，每个单 token
ubatch 也是对的"），修法是按行、按张量自己的 stride 读。本附件 A 的采集侧一直没跟上，因为这个缺陷
只在 `n_tokens > 1` 时显形，而严格校验、三次逐字节一致、`build_hotness` 零未知层**都只验形状**。

**修法与复采（2026-12-04，同一台机器、同一 prompt、同一 `-b 2048`）。** 回读改成逐行、按 `t->nb[1]`
（fork 侧，keep-out-of-git）；复采一次后 `trace_check` 判定 **ok**（块分区 0/3458、零重复 0/3458、
`distinct 比 0.339`），生成段 **1008/1008 行与旧件逐位相同**，prefill 段只有 65/26,671 行相同。
旧件保留，但标记为 **pre-fix：prefill 段不可用于任何路由统计**（去重率、逐层画像、缓存 A/B 回放）。

**闸门补强。** `engine/backend/trace.py` 新增 `routing_sanity()`，`engine/cli/trace_check` 出报告
（`--strict` 非 ok 退 1），`engine/cli/trace_stats` 判定非 ok 时打一行 WARN。三项信号：块分区率、
零重复率对独立均匀期望的倍数、`distinct` 比。有 `step` 字段时按 `step` 分组（那才是真正的 ubatch），
没有才退化成 top_k 连批。硬判据只在 `n_experts ≤ 8·top_k` 时有功效，大专家数模型只报 suspect——
512 专家那份 trace（qwen4exp，2026-12-01 采集，用的是同一份 header）在硬判据上无功效，只由
`distinct 比 1.027` 判为 suspect。**它早于本次修复，prompt 段应当同样受影响**：缺陷在这种规模下的
签名是"每 10 行读到的 100 个槽位几乎互不重复"，实测正是 96–100 个不同 id（独立抽样期望 90.8），
所以那份 trace 的 prompt 段同样不该用于路由统计；要拿到有效的第二条 trace，得用修好的 build 重采。

**机制验到了哪一步。** 把"修复前的第 8k 行 = 第 k 个 token 的真 top-8"当预测，与修复后的复采件逐行比：
k=0..63 在层 0–14 **全部 15 层上 960/960 全中**，k≥64 是 **0/158 全不中**。即这条机制在前 64 个 token
（4,096 个 int = 16 KB）上逐位验证过；第 64 个 token 之后 argsort buffer 的排布不再是线性的（像按 4,096
元素分块、块序与线性不同），没有那个内核的源码就无法断言块序。这不影响"旧件 prefill 段整体不可用"
这个结论。
