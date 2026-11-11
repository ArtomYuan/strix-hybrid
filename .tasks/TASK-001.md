# TASK-001 — E3A：olMoE 真路由 trace 捕获（llama.cpp-rocm fork 侧）

```yaml
status: blocked
phase: E3-min（ADR-0015 草案已立，本卡为开工第一卡）
blocked_by: 管理员开工指令 + 代理链路稳定窗口
done_when: >
  host-a 的 llama.cpp-rocm fork 打补丁（MOE_TRACE 开关，协议 v0）后，olMoE q4_k_m
  单机生成 >=256 token 且词表 sanity 通过；trace 文件被 engine.backend.trace.read_trace
  严格校验通过，且覆盖 >=1000 token_pos x 16 layer 的路由行；trace_stats 产出 per-layer 画像
evidence:
  - "~/agent-workspace/output/e3-trace/trace_olmoe-1b-7b-0924-q4_k_m.jsonl（行数与层覆盖统计）"
  - "profile md（top1 占比 / 90% 覆盖所需专家数 / top5，trace_source=measured:*）"
  - "fork 仓库补丁 commit 指针 + 该库 CHANGELOG 条目（family 规范）"
scope:
  - "（fork 库）src/ llm build 的 MoE 路由宿主捕获点 —— 由 TASK-001a 侦察确定"
  - "本库无代码改动（消费端 v0.5.0 已接好：backend/trace + cli/trace_stats）"
subcards:
  - "001a 侦察：当前 llama.cpp 版本 MoE top-k 的宿主可见形态（张量名/计算点），定补丁落点"
  - "001b 补丁 + dump（协议 v0，一行/层/token）"
  - "001c 捕获运行 + 校验 + 画像；随后 plan/cache 换 measured 标签复跑 A/B"
notes: >
  trace 是大体积数据，不进任何 git 库（ADR-0015 Consequences）；本卡完成即解锁 E1b
  真口径与 E2 的 measured 半边；合成标签（synthetic:*）在报告中退位为对照基线。
```
