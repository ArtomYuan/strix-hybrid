# TASK-001 — E3A：olMoE 真路由 trace 捕获（llama.cpp-rocm fork 侧）

```yaml
status: done
phase: E3-min（ADR-0015 已 accepted，本卡为开工第一卡）
blocked_by: 无（2026-11-30 收口，见文件末尾 收口记录）
done_when: >
  host-a 的 llama.cpp-rocm fork 打补丁（MOE_TRACE 开关，协议 v0）后，olMoE q4_k_m
  单机生成 >=256 token 且词表 sanity 通过；trace 文件被 engine.backend.trace.read_trace
  严格校验通过，且覆盖 >=1000 token_pos x 16 layer 的路由行；trace_stats 产出 per-layer 画像
evidence:
  - "~/agent-workspace/output/e3-trace/trace_olmoe-1b-7b-0924-q4_k_m.jsonl（行数与层覆盖统计）"
  - "profile md（top1 占比 / 90% 覆盖所需专家数 / top5，trace_source=measured:*）"
  - "fork 仓库补丁 commit 指针 + 该库 CHANGELOG 条目（family 规范）"
  - "实测：e3/state/r3-trace6.txt —— 原始 45,886 行、16 层、层 0-14 各 2977 个 token_pos、层 15 共 1200 个"
  - "实测：e3/trace/olmoe-1b-7b-q4km.clean.jsonl.gz（45,855 行，解压 11,678,299 B）+ e3/trace/olmoe-q4km.profile.md"
  - "实测：e3/state/r3-local-validate.txt（本机严格校验）+ 395-B 上 build_hotness（3,072 单元，0 未知层/id）"
  - "实测：同参数两次运行 trace 逐字节一致（e3/state/r3-trace-det.txt）"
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

收口记录（2026-11-30）: >
  执行机是 host-b（395-B）而不是本卡写的 host-a：olMoE 两个量化件与 HIP 版 llama-k1 都在 B，
  host-a 上没有该 fork 的源码树。落点侦察（001a）结论：`llm_graph_context::build_moe_ffn` 里
  `ggml_build_forward_expand(gf, weights)` 之后拿到的是专家 GEMM 真正消费的 ids/weights；
  读回必须走调度器 eval callback（算完整个图再读会读到被复用的内存，实测 27,836 行负权重、
  16 行重复 expert id）。词表 sanity 只做了间接确认（连跑 1200 个生成 token、退出码 0），
  **没有**单独 dump token 序列比对。补丁与脚本在内网笔记树 e3/patch/moe-trace/（不进本库）。
  host-a 上重做一遍仍值得：那台的 llama.cpp-rocm 融合库是另一份代码。
