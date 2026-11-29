# 采用记录：agent-ready-repo-spec

> 本文件是 `adoption/record`（旧 `R063`）要求的采用记录，载体在**被管理的仓库内**——写在别处等于没写。
> 结构照 `agent-ready-repo-spec` 的 `templates/adoption.md.tmpl`；规范只提供选项，**决定与理由记在这里**。

- **specVersion**：3.0.0（55 条判据 / 8 板块，ADR-0009 无检查器）
- **采用日期**：2026-11-29
- **决策人**：@ArtomYuan
- **目标档位**：L2
- **复审日期**：2027-02-28

## 决定

| # | 决定 | 选择 | 落点（缺了就不算采用） |
|:--|:--|:--|:--|
| 1 | 目标档位 | L2 | 本文件 + 按 `spec/rules/README.md` 逐条对表 |
| 2 | PR 门禁 | 必须 PR；批准数 0；只允许 squash | ruleset `protect-master`（id `28331214`，`~DEFAULT_BRANCH`） |
| 3 | 管理员是否可绕过 | 不允许 | 同 ruleset：`bypass_actors: []`、`current_user_can_bypass: never` |
| 4 | 必需检查 | 无（本库不设 CI，见「未采用」） | ruleset 不含 `required_status_checks` |
| 5 | 提交规范 | 仅文档约定，无 commitlint | `AGENTS.md` 的「提交约定」一节 |
| 6 | agent 归属 | author=人 / committer=Agent / `Assisted-by:` trailer；**不用** `Co-authored-by` | `AGENTS.md` §4 |
| 7 | agent 指令形态 | 单根 `AGENTS.md`，无平台级指令文件 | `AGENTS.md` |
| 8 | 权限基线 | 不适用：本库无仓内共享工具配置文件 | 见「未采用」 |
| 9 | 硬约束形态 | 本地门禁（`make engine-test` / `make security-scan`）+ GitHub ruleset | `Makefile`、`AGENTS.md` §8、ruleset |
| 10 | 文档集 | README（双语）/ LICENSE / CHANGELOG（双语）/ ADR / ARCHIVE / ROADMAP | 对应文件本身 |
| 11 | 平台设置 | 见「设置」节 | 本文件 |

## 未采用

> 写清「不做」与「为什么」。不写，下一个人会当成漏了，然后顺手补错。

- **CI workflow**（`settings/ci-exists` R005、`settings/required-check-names` R043、`settings/workflow-permissions` R061）
  —— 家族规范 §8「GitHub 不存 workflows」，门禁本地化。
  **代价已认**：PR 上没有可拒绝 agent 的机器依据，ruleset 的必需检查只能留空。
  **恢复路径**：开始接受外部协作或需要第三方复核时，先加一个只读、无 secrets、Action 固定到 40 位 SHA 的 workflow，再补一条 ADR 说明这次例外。
- **CODE_OF_CONDUCT**（`documents/code-of-conduct` R021）—— 单人维护，不收外部贡献。
- **commitlint**（`governance/commit-lint-carrier` R028）—— 无自动生成 CHANGELOG 的需求；格式由 `AGENTS.md` 约束。
- **共享工具配置文件 / `permissions.deny`**（R024 / R026）—— 本库没有仓内的工具配置文件（Agent 配置在设备上）。
  **条件一旦成立（引入仓内配置），这两条立即生效**：文件必须提交、`deny` 必须非空。
- **`require_extra_approval_for_unattributed_changes`** —— ruleset 里**显式设为 `false`**。
  GitHub 新建 ruleset 默认 `true`，而本库的 PR 多为 Agent 代提交（`committer: DSH Agent`），单人维护下没人能点第二次批准，开着等于把 PR 永久锁死。
  **恢复路径**：有第二位复核人时打开。

## 已排期的缺口（是「还没做」，不是「不采用」）

| 判据 | 现状 | 计划 |
|:--|:--|:--|
| R031 命令节 / R032 禁区节 / R041 提交约定 / R042 语言 / R045 不可信输入 | `AGENTS.md` 缺这五节 | 下一个 PR 一次补完（属 §9 协议文档，避免二次触碰） |
| R037 `AGENTS.md` 引用失效 | `docs/decisions/0014` 缺 `.md`；`/home/user` 占位写法 | 与上一条同批 |
| R066 过期计数 | `README.md` / `README.en.md` 三处：27 项单测→**34**、16 项断言→**34**、ADR 0001–0014→**0001–0015** | 与文档改名同批，并改成指向唯一事实源 |
| R022 / R023 / R038 | `docs/INDEX.md`（大小写）、`docs/decisions/`（规范认 `docs/adr/`） | 一次 `git mv` + 约 35 处引用同步 |
| R064 / R065 / R067 / R070 | 4 个 tag、**0 个 Release 页**；版本节无「升了哪一位、为什么」；`v0.1-lab` 于 2026-11-10 随历史重写移出本库（旧锚 `320e462` 只在私有归档库） | 补 Release 页（**平台操作，非文件**）+ 在 `v0.2.0` 正文写清 tag 去向 |
| R011 / R012 / R013 / R020 / R039 | 无 CODEOWNERS、PR 模板、Issue 模板、`SECURITY.md` | 与 PR 流程配套补 |
| R044 | 无 CODEOWNERS；规则面靠 ruleset + 单维护者 | 有第二位维护者时补 CODEOWNERS 并开 Require review |
| R062 凭证 | 已改用短效令牌：GitHub App installation token（有效期 1 小时，用完立即 `DELETE /installation/token`）；classic PAT 与细粒度 PAT 用过即撤 | 已执行；不再长期存放凭据 |

## 设置

> 平台设置没有任何工具读得到，只存在于这张表和某个人的点击历史里。
> **少了「谁能改」这一列，这张表记录的是愿望，不是状态。**

| 设置 | 值 | 谁能改 |
|:--|:--|:--|
| 可见性 | public（2026-11-29 变更，变更前跑过标识扫描与残留探测） | @ArtomYuan |
| ruleset `protect-master`（id `28331214`） | `deletion` + `non_fast_forward` + `required_linear_history` + `pull_request`（批准 0、squash only）；`bypass_actors: []` | @ArtomYuan |
| 合并方式 | 只允许 Squash；合并后自动删分支 | @ArtomYuan |
| Actions 默认权限 | `read` | @ArtomYuan |
| Secret scanning / Push protection | 均 `enabled` | @ArtomYuan |
| 必需检查 | 无 | @ArtomYuan |

## 复审

- **复审日期**：2027-02-28
- **触发复审**：`specVersion` 升号（声明自动转为待复核）/ 出现第二位维护者 / 开始接受外部 PR / 引入 CI
- **破窗流程**：临时绕过门禁需管理员当次指令，并记入 `CHANGELOG` 的 `[Unreleased]`

## 备注

- 平台设置（ruleset、必需检查、Actions 权限、代码安全开关）没有任何工具读得到，只能靠本表 + 人工核对；仓库内文件可以直接打开核对。
- `specVersion` 一升，本文件的符合性声明自动作废待复核（见 `agent-ready-repo-spec` `spec/README.md`「符合性声明」四个条件）。
