# 采用记录：agent-ready-repo-spec

> 本文件是 `adoption/record`（旧 `R063`）要求的采用记录，载体在**被管理的仓库内**——写在别处等于没写。
> 结构照 `agent-ready-repo-spec` 的 `templates/adoption.md.tmpl`；规范只提供选项，**决定与理由记在这里**。
> 每个"采用"都必须有落点；没有落点的决定等于没采用。

- **specVersion**：5.0.0（57 条判据 / 8 板块）。4.0.0 与 5.0.0 两批把「怎么做」里一直有、判据句却没写的实质约束补进判据句（main-protection 的 ≥1 人工批准、governance/owner 的 Code Owners 评审、pr-template 的五项内容等），判定结果变严。本记录于 2026-12-02 按 5.0.0 重核重签。
- **采用日期**：2026-11-29（初签 3.1.0）；**重签日期**：2026-12-02（3.3.2 → 5.0.0）
- **决策人**：@ArtomYuan
- **目标档位**：L2
- **复审日期**：2026-03-02

> **符合性声明**：本仓库符合 `agent-ready-repo-spec` **5.0.0**，目标档位 **L2**。
>
> **三处未满足的 `should`**（`settings/ci-exists`、`settings/main-protection` 的必需检查一项、
> `governance/owner`）见下方「未采用」。
> **三处判为「不适用」**（`settings/workflow-permissions`、`layout/tool-settings`、
> `agent-config/permissions-deny`——前提不成立：本库没有 `.github/workflows/`，也没有仓内工具配置）见「不适用」节。
> 其余 `should` 均已满足并写明落点。本声明在 `specVersion` 升号时自动作废，按复审日期重签。

## 决定

| # | 决定 | 选择 | 落点（缺了就不算采用） |
|:--|:--|:--|:--|
| 1 | 目标档位 | **L2**（@ArtomYuan 2026-11-29 确认；L1 只差一条偏离但放弃"可追溯"，L3 的"可拒绝"目前只有人工批准） | 本文件 + 按 `spec/rules/README.md` 逐条对表 |
| 2 | PR 门禁 | 必须 PR；批准数 **1**（2026-12-02 回读 ruleset 实测）；只允许 squash | ruleset `protect-master`（id `28331214`） |
| 3 | 管理员是否可绕过 | 不允许 | 同 ruleset：`bypass_actors: []`、`current_user_can_bypass: never` |
| 4 | 必需检查 | 无（本库不设 CI，见「未采用」） | ruleset 不含 `required_status_checks` |
| 5 | 提交规范 | 仅文档约定，无 commitlint | `AGENTS.md` §12 |
| 6 | 提交身份 | `KujiraAgent[bot] <357582985+KujiraAgent[bot]@users.noreply.github.com>`；人类署名走正文 `Co-authored-by:` | `AGENTS.md` §15 |
| 7 | agent 指令形态 | 单根 `AGENTS.md`，无平台级指令文件 | `AGENTS.md` |
| 8 | 权限基线 | 不适用：本库无仓内共享工具配置文件 | 见「不适用」节 |
| 9 | 硬约束形态 | 本地门禁（`make engine-test` / `make security-scan`）+ GitHub ruleset | `Makefile`、`AGENTS.md` §11、ruleset |
| 10 | 文档集 | README（双语）/ LICENSE + NOTICE / CHANGELOG（双语）/ ADR / ARCHIVE / ROADMAP / CONTRIBUTING / SECURITY | 对应文件本身 |
| 11 | 发布物 | 每个版本 tag + Release 页（四节正文 + 升号理由） | `releases/tag/v0.2.0` 起的 3 个 Release 页 |
| 12 | 平台设置 | 见「设置」节 | 本文件 |
| 13 | 提交身份约定（`governance/commit-identity`，3.2.0 新增） | 采用：bot 身份 + 人类署名 + PR+squash 三行写进 `AGENTS.md` | `AGENTS.md` §15（身份值同第 6 行） |
| 14 | 记录边界（`documents/environment-independent`，3.3.0 新增） | 采用：仓库只留与环境无关的陈述，环境现场进本地日志（`.local/devlog/`，整个目录被忽略） | `docs/`（`npu/npu-bringup.md` 改写、`.tasks/` 移除）+ `.gitignore` 的 `.local/` + `AGENTS.md` §15 末行 |

## 未采用

> 写清「不做」与「为什么」。不写，下一个人会当成漏了，然后顺手补错。
> **本节每条要么是某个未满足的 `should` 的书面理由（条件 2），要么是明确不采用的 `may`**——后者不影响符合性，保留是为了让人知道那是决定，不是遗漏。

- **CI workflow（`settings/ci-exists`，旧 `R005`）**
  **判据句要求**：存在 CI 工作流，且至少跑 lint 与 test。
  **本库实测**：`git ls-tree -r HEAD .github/workflows` 无输出——一个 workflow 都没有。家族规范 `AGENTS.md` §8 明写「GitHub 不存 workflows」，门禁全在本地（`make engine-test` / `make security-scan`）。
  **代价**：PR 上没有可拒绝 agent 的机器依据，检查只能靠人在本地跑。
  **恢复路径**：开始接受外部协作、或需要第三方复核时，先立 ADR，再加一个只读、无 secrets、Action 固定到 40 位 SHA 的 workflow。
- **ruleset 里的必需检查（`settings/main-protection`，旧 `R060` 的「必需检查」一项）**
  **判据句要求**：必须 PR 且 **≥1 人工批准** + **必需检查** + 禁止删除与强推 + admin 不可绕过。
  **本库实测**（2026-12-02 回读 ruleset `28331214`）：`required_approving_review_count: 1` ✅、`deletion`/`non_fast_forward` ✅、`bypass_actors: []` 与 `current_user_can_bypass: never` ✅、`allowed_merge_methods: ["squash"]` ✅、`required_linear_history` ✅；**唯一缺项是 `required_status_checks`**——没有 CI 就没有检查名可填。
  **代价**：测试红了不会挡住合并。
  **恢复路径**：同 R005——先有 workflow，再把 job 名从下拉里选进 `required_status_checks`（顺序：先加 job → 改 ruleset → 下个 PR 删旧 job）。
- **治理面的独立 owner 与 Code Owners 评审（`governance/owner`，旧 `R044`）**
  **判据句要求**：治理面有**独立** owner，**且**开启 `Require review from Code Owners`，agent 不能自行修改。
  **本库实测**（2026-12-02 回读）：`.github/CODEOWNERS` 四行全部指向 `@ArtomYuan`（同一人）；ruleset 的 `require_code_owner_review: false`。两项都不成立。
  **代价**：`CODEOWNERS` 现在是索引，不是闸门——改了治理面也不会被强制指派评审。
  **恢复路径**：出现第二位人类维护者时，把 `/AGENTS.md`、`/.github/` 指给第二人并打开该开关；在此之前按条件 2 写成偏离（本节）。
- **CODE_OF_CONDUCT（`documents/code-of-conduct`，旧 `R021`）** —— 单人维护，不收外部贡献。
- **commitlint（`governance/commit-lint-carrier`，旧 `R028`）** —— 无自动生成 CHANGELOG 的需求；格式由 `AGENTS.md` §12 约束。
- **`require_extra_approval_for_unattributed_changes`** —— ruleset 里**显式设为 `false`**（GitHub 默认 `true`；单人库 + bot 代提交会把 PR 永久锁死）。有第二位复核人时再打开。

## 不适用

> 条件式判据的前提在本库不成立，**不计入偏离**。写清楚是哪个前提不成立，否则下一个人会当成漏了。

- `settings/workflow-permissions`（旧 `R061`）—— 本库没有 `.github/workflows/`，无 workflow 可声明 `permissions`、无第三方 Action 可钉 SHA。
- `layout/tool-settings`（旧 `R024`）—— 本库不提交仓内的共享工具配置文件（agent 配置在设备上，见 `AGENTS.md` §15 与 `.gitignore`）。
- `agent-config/permissions-deny`（旧 `R026`）—— 同上，没有仓内权限声明文件，`deny` 清单无落点。

## 本轮落地（2026-11-29）

| 判据 | 落点 |
|:--|:--|
| `R010` `R011` `R012` `R013` `R020` | `CONTRIBUTING.md`、`.github/CODEOWNERS`、`.github/PULL_REQUEST_TEMPLATE.md`、`.github/ISSUE_TEMPLATE/`、`SECURITY.md` |
| `R015` `R016` | `.editorconfig`、`.gitattributes` |
| `R022` | `docs/INDEX.md` → `docs/index.md` |
| `R027` | `NOTICE`（`Copyright (c) 2026 ArtomYuan`） |
| `R031` `R032` `R037` `R041` `R042` `R045` | `AGENTS.md` §10–§14 + §3.4 失效引用 |
| `R039` `R048` `R049` | PR 模板：自检 5 条 / agent 参与声明 / 怎么回滚 |
| `R064` `R065` `R067` `R068` `R070` | 3 个 Release 页（四节 + 升号理由）；`v0.1-lab` 在 `ARCHIVE.md` 标 Superseded |
| `R066` | `CHANGELOG` `[Unreleased]` 不再写死测试计数 |

## 设置

> 平台设置没有任何工具读得到，只存在于这张表和某个人的点击历史里。
> **少了「谁能改」这一列，这张表记录的是愿望，不是状态。**

| 设置 | 值 | 谁能改 |
|:--|:--|:--|
| 可见性 | public（2026-11-29 恢复，变更前跑过标识扫描与残留探测） | @ArtomYuan |
| ruleset `protect-master`（id `28331214`） | `deletion` + `non_fast_forward` + `required_linear_history` + `pull_request`（**2026-12-02 回读**：`required_approving_review_count: 1`、`require_code_owner_review: false`、`squash` only、`dismiss_stale_reviews_on_push: true`、`require_last_push_approval: true`、`required_review_thread_resolution: true`）；`bypass_actors: []`、`current_user_can_bypass: never`；无 `required_status_checks` | @ArtomYuan |
| 合并方式 | 只允许 Squash；合并后自动删分支 | @ArtomYuan |
| Actions 默认权限 | `read`（本轮未回读，沿用 2026-11-29 早先的 API 回读值） | @ArtomYuan |
| Secret scanning / Push protection | 均 `enabled`（本轮未回读，同上） | @ArtomYuan |
| 必需检查 | 无（见「未采用」） | @ArtomYuan |
| Release 页 | `v0.2.0` / `v0.3.0` / `v0.4.0` 三个，2026-11-29 由 bot 建、管理员"发"后 Publish | @ArtomYuan |

## 复审

- **复审日期**：2026-03-02
- **触发复审**：`specVersion` 升号（声明自动转为待复核）/ 出现第二位维护者 / 开始接受外部 PR / 引入 CI
- **破窗流程**：临时绕过门禁需管理员当次指令，并记入 `CHANGELOG` 的 `[Unreleased]`

## 备注

- 平台设置（ruleset、必需检查、Actions 权限、代码安全开关）没有任何工具读得到，只能靠本表 + 人工核对；仓库内文件可以直接打开核对。
- `specVersion` 一升，本文件对应的符合性声明自动作废待复核（见 `agent-ready-repo-spec` `spec/README.md`「符合性声明」四个条件）。
- 符合性声明由仓库主人写；本文件顶部是声明原文，下方记录决定、落点与理由。

## 变更说明

- 2026-12-02 由 3.1.0 重签到 3.3.1：新增的 `governance/commit-identity`（3.2.0）与
  `documents/environment-independent`（3.3.0）两条 `should` **均已满足**，落点见决定表第 13、14 行；
  3.3.1 只改本地日志落点（`.local/devlog/<YYYY-MM-DD>.md`），判据未变。判据无收紧，档位维持 L2。
- 2026-12-02 重签到 3.3.2：判据零变化；3.3.2 把「未满足 ≠ 不适用」的二分写进 `adoption/record` 正文
  并给模板补了「不适用」节，本库在上一轮已按同一写法记录，本次仅更新版本锚。
- 2026-12-02 重签到 4.0.0 与 5.0.0 两批：判据句补上了「怎么做」里一直有的实质约束
  （主要是 main-protection 的 ≥1 人工批准、governance/owner 的 Code Owners 评审、
  pr-template 的五项内容）。判据本身未变，是判据句与指导对齐，本库据此重核。
  本轮按新判据句改掉两处可改项（PR 模板补「影响面」、CHANGELOG 版本节补升号依据），
  其余仍为三处未满足（R005 / R060 必需检查 / R044）；ruleset 回读把「批准数」从过期的 0 更正为 1。
- 同日修正：声明把「未满足的 `should`」与「前提不成立的**不适用**项」分开表述——
  `governance/owner` 补入未满足清单，三条前提不成立的判据（`R061`、`R024`、`R026`）移入「不适用」节。
