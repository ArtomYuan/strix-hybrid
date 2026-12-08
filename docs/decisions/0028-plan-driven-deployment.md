# ADR-0028 — 部署配置由计划驱动，启动时向后端核对

**Date:** 2026-12-08
**Status:** accepted（随 PR #45 合入，2026-12-08 补转正）

## Context

`planner` 现在给出的是**一份计划**：几个槽、每槽多少上下文、要不要 FA。`router` 那边吃的还是
`serve.json` 里一个整数 `slots`，两者之间没有任何引用关系。也就是说，决定「跑什么形状」的地方和
「按什么形状记槽」的地方，各写各的。

这不是理论上的不整洁，S1 到 S4 已经漂过一次：ADR-0022 的硬约束写「一个后端一个在飞请求」，
而 `serve.json` 的示例写着 `"slots": 2`。漂移的代价不对称——写小了浪费容量，**写大了会把请求
塞进后端不存在的槽**：`id_slot` 越界要么被后端忽略（请求落错槽，前缀亲和全废），要么直接报错。
两台机两个后端时，这种错还只出现在其中一台上，更难看出来。

R4（`e3/router4/`）刚把 4 槽 × 256K 经 router 跑通，说明「部署形状 = 一份计划」马上就是日常操作，
不只是理论问题。

## Options

1. **只写文档**：在 `engine/README.md` 里说清楚每一档要给什么 flags。
2. **启动时核对**：`serve.json` 可以写 `plan`，启动时用后端自己的 `/props` 对一遍，不一致就拒绝启动。
3. **运行时自适应**：读后端 `/slots` 动态调整 `SlotPool` 的大小。

## Decision

选 **2**。

- 选 1 不行的理由不是"不够优雅"，是它已经被证明会漂——上面那次就是没有代码拦的结果。
- 选 3 不行：槽数是后端进程启动参数（`-np`），运行时改不了。能变的只有路由侧的簿记，那等于
  "假装对齐"，比不对齐更危险。

## 设计

- `serve.json` 的上游块可以写 `"plan": {"slots": 4, "ctx_per_slot": 262144, "fa": "on"}`；
  也可以继续写裸 `"slots": 2`（向后兼容）。**给了 plan 就以 plan 的 slots 为准**。
- 启动时读每个带 plan 后端的 `/props`：
  - `total_slots` 必须等于 `plan.slots`；
  - `default_generation_settings.n_ctx` 必须等于 `plan.ctx_per_slot`；
  - 任一不等 ⇒ **拒绝启动**，逐个报「哪个后端、计划说什么、后端报什么」。
- **后端不可达不算错误，只警告**，进程继续起。理由：router 的设计本来就要能绕开一台掉线的机器
  （S4 A4：host-b 下线后 0.426 s 回落 host-a）。把"掉线"和"配置写错"当同一类事处理，会把降级能力
  一起禁掉。
- `fa` **不核对**：`/props` 不报 FA，它是启动 flag 而不是可观测状态。plan 里记下来是为了让人看得见
  这个形状会改 id，不是为了校验。
- `router.stats()` 的每个上游多一个 `plan` 字段，运行时能看到"这台是按哪份计划在跑"。
- `plan_run --json` 增加 `fa` 字段，于是
  `plan_run --ctx 262144 --slots 4 --allow-output-change --json` 的输出可以直接摘出
  `{slots, ctx_per_slot, fa}` 粘进 `serve.json`——计划与部署配置是同一个来源。

## Consequences

- 配置写错的表现从「少量 5xx / 请求落错槽 / 两台行为不一致」变成「启动就失败，并且指名道姓」。
- 代价：带 plan 的后端必须在 router 启动时活着（或者接受"未验证"的警告）。冷启动 256K 要 ~2.5 min，
  这个顺序是可接受的。
- 远端节点离线时，plan 处于"未验证"状态，`/stats` 里仍报 plan——这是记录，不是保证。

## Not claimed

- 不核对 `fa`，也不核对后端实际加载的模型字节（`fingerprint` 只用于 KV 文件命名，不用于这里）。
- 不做热重载：改 plan 要重启 router；改槽数要重启后端。
- 不声称核对能发现"计划本身不合理"——那件事在 `planner` 的档位表里，不在启动检查里。

## Revisit trigger

- 需要一份 plan 池（同一台机按请求形状换档）时：现在的模型是"一个后端一份计划"，多计划要重新设计
  上游选择，不能靠这个检查兜。
- `llama-server` 的 `/props` 开始报 FA 时：把 `fa` 加进核对，并去掉 §Not claimed 的第一条。

## 生成器与核对器同源（2026-12-08）

上面那条 Decision 让 router 能**核对**计划，但计划还得有人手抄进 `serve.json`——核对拦住的是抄错，
不是抄这件事。这一节补上写的一侧：

```
plan_run --ctx 262144 --slots 4 --allow-output-change --base serve.json --serve-config out.json
```

`--base` 与 `--serve-config` 成对出现，缺一个是用法错误。必需 base，因为 fingerprint（模型 sha、构建 id、
ctx、KV 类型）是部署数据——规划器不该编一个模型哈希出来。

产出 = base 的副本，每个上游加 `plan: {slots, ctx_per_slot, fa}` 并**去掉裸 `slots`**：一个来源，
不是两个。所有上游拿同一份计划，因为它们是副本。

两条拒绝：

1. **RoPE 一律拒绝**。`serve.json` 的 plan 只有 `slots` / `ctx_per_slot` / `fa`，而 512K 还要
   `--rope-scale`；`check_plans` 只看 `total_slots` 与 `n_ctx`，会把一个**没开 RoPE 的后端**当成合规。
   核对器看不见的东西，生成器必须自己拒绝——即使给了 `--allow-output-change`（那只是允许改 id，
   不是允许丢 flag）。
2. `planner.problems()` 非空时不写（例如 ctx 超过模型上限而没开 RoPE）。

**Consequences**

- 部署配置变成 `plan_run` 的输出，`serve.json` 里的 plan 与启动核对读的是同一份数据。
- 「抄错」这个错误类别消失：不是被拦住了，是没有可抄的东西。
- 代价：`--base` 得先手写一份（或从既有部署拿一份）——fingerprint、listen、cache 仍要人提供。

**Not claimed**

- 不核对 `fa`（`/props` 不报它），也不核对后端实际加载的模型字节。
- 不生成后端的启动命令：flags 仍然靠 `plan_run` 打印，人拿去过一遍。
- 不改变「先起后端、再起 router」的顺序——带 plan 时 router 启动会读 `/props`，后端没起就只是警告。

**Revisit trigger**

- `llama-server` 的 `/props` 开始报 RoPE / FA 时：把这两项做成可表达、可核对，并去掉上面第一条拒绝。

