# ADR-0015 — E3-min 后端选型与路由 trace 提取（草案）

**Date:** 2026-11-12
**Status:** proposed（待管理员指令定稿；E3-min 开工即复核）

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

## Decision（草案）

**选项 1。** `engine/backend/` 定为两级：
- `adapter`：模型/llama 运行时边界（本阶段实现 llama-cli 一次性生成为主，llama-server 常驻后续再议）；
- `trace`：**JSONL trace 协议**（本 ADR 附件 A 定义），`trace_stats` 把真 trace 变成 `gsq_rco.load_stats` 兼容的热度图，
  直接喂给已有的 cache/placement——真数据换入点只有一处，接口已存在。

未决（开工第一张任务卡 TASK-E3A 解决）：
- 当前 llama.cpp 版本里 MoE top-k 的宿主可见形态（图上张量名 / 计算位置），确定补丁落点；
- olMoE 在 llama.cpp-rocm 上的可跑性（gfx1151/vulkan 路径）与最大 trace 长度；
- trace 与引擎单元 uid 的映射函数按真实张量命名验证（合成件上已验证过映射逻辑本身）。

## Evidence

- cache/placement 的 `trace_source` 字段与 `load_stats` 接口（engine 代码，v0.4.0）；
- olMoE 非均匀性与 A/B 实测（engine/README E1 节）；
- host-a llama.cpp-rocm 部署记录（内网 docs/deployments）。

## Consequences

- 补丁进我们自己的 fork 库，不进上游；fork 的 CHANGELOG 按 family 规范同步。
- trace 文件是大体积数据：**不进任何 git 库**（内网 `~/agent-workspace/output/` 存管），库内只存协议与小型抽样（如要存样例，须 <100 KB 且无外部语料版权问题——olMoE 输出文本可公开口径待定）。

## Revisit trigger

llama.cpp 上游提供官方路由导出钩子；或 E4 需要跨机 trace（格式届时按兼容性扩展，token_pos → global_step）。

## 附件 A — trace JSONL 协议 v0（本草案随代码落定）

```json
{"v":0,"layer":5,"token_pos":137,"top_k":8,"experts":[{"id":42,"w":0.21},{"id":7,"w":0.13}],"n_experts":64}
```

`v` 协议版本；`layer` 引擎侧 0-based blk 编号；`token_pos` 单请求内 0-based；
`experts` 按选中序排列；`n_experts` 来自模型元数据。一行一次路由。校验器在 `engine/backend/trace.py`。
