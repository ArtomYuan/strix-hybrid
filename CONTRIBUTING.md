# 贡献指南

本库是单人维护的推理引擎仓库。**贡献前先读 [`AGENTS.md`](AGENTS.md)**——它是人与 Agent 共用的操作边界，
包含修改边界（§2）、不可逆操作审批（§3）、身份与归属（§4）、安全基线与令牌卫生（§5）。

## 分支模型

- `master` 受 ruleset 保护：**必须走 PR**、只允许 squash、禁强推、禁删分支、线性历史。
- 分支名：`feat/<slug>`、`fix/<slug>`、`docs/<slug>`、`chore/<slug>`。

## 提交格式

- Conventional Commits：`type(scope): subject`（type 取值见 `AGENTS.md` §12）。
- 正文四段：**为什么 / 改了什么 / 怎么验证的 / 不确定的地方**。
- Agent 代提交时保留 `Assisted-by: DSH (<model>)` trailer，`author` 仍是人（`AGENTS.md` §4）。

## PR 流程

1. 按 [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) 写正文；
   **「怎么验证的」要贴真实命令与输出**，没有证据的结论按「未验证」处理（`AGENTS.md` §6）。
2. 一个 PR 一个目的。混了多个目的的 PR 会被要求拆开——**回滚粒度就是评审粒度**。
3. 判据类改动（规则、闸门、阈值）要能对应到 `AGENTS.md` 或 `docs/adoption.md` 的一行；
   只改文档的，给出可复现的核对方式（命令、链接检查、逐条对照）。
4. 安全漏洞**不要开公开 issue**，走 [`SECURITY.md`](SECURITY.md) 的私密通道。

## 评审与响应

- 单人维护：**7 个自然日内**给出第一次回应；超过 7 天没有回应，可以再 ping 一次 `@ArtomYuan`。
- 合入标准：能通过 `make engine-test`（若涉及引擎）与 `make security-scan`（每次 push 前）；
  改协议文档（`AGENTS.md`、README 章节）需要维护者当次指令（`AGENTS.md` §9）。
