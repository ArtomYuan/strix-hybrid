[English](CHANGELOG.en.md) | [简体中文](CHANGELOG.md)

# 更新日志

## [Unreleased]
- 可见性：按管理员指令于 2026-11-29 恢复 **public**；变更前跑过标识扫描（工作树 106 文件 + 全历史 312 blob / 117 提交 / 提交信息，均 0 命中）与旧对象残留探测（`ba68a44`、`320e462`、`1f4c81b` 全部 422）。同日启用 ruleset `protect-master`：必须 PR、批准数 0、只允许 squash、禁强推、禁删分支、线性历史，`bypass_actors` 为空——**`master` 直推自此关闭**。
- 可见性：按管理员指令 `PATCH private`（2026-11-13），strix-hybrid 由 public 转为 **private**；外部主页/raw/codeload 实测 404、匿名 clone 401，owner refs 与 tags 完好。对外发布纪律不变，恢复 public 需另一次显式指令。

### 新增
- `docs/adoption.md`：`agent-ready-repo-spec` **3.0.0** 采用记录——目标档位 L2、每项决定的落点、未采用项与理由、已排期缺口、平台设置表（含"谁能改"）、复审日期。对应 `adoption/record`（旧 `R063`）；同时为 R005/R043/R061 的偏离留下书面理由。
- E3-min 离线件：`engine/backend/trace.py`（JSONL 路由 trace 协议 v0：校验/画像/hotness 侧车，ADR-0015 附件 A）、`engine/backend/adapter.py`（runner 契约，只组命令不谎称执行）、`engine/cli/trace_stats.py`。
- `.tasks/TASK-001.md`：E3A 真 trace 捕获任务卡（done_when/evidence/子卡 001a-c；status=blocked 待指令）。
- 测试新增 7 项：协议严格校验、measured→unit uid 映射、measured hotness 贯通 plan/cache、adapter 契约不越权（项数以 `make engine-test` 的输出为准）。
- `AGENTS.md`：人与 Agent 共用的协作规则（启动/收尾顺序、修改边界、不可逆操作审批清单、身份与归属、安全基线、完成判定、交接契约、门禁位置、元规则）。
- 协作入口六件：`.github/CODEOWNERS`、`.github/PULL_REQUEST_TEMPLATE.md`、`.github/ISSUE_TEMPLATE/{bug,feature}.yml` + `config.yml`、`SECURITY.md`、`CONTRIBUTING.md`，对应 `R011` / `R012` / `R013` / `R020` / `R010`；`docs/index.md` 治理节补两个入口。PR 模板里含 agent 参与声明与「怎么回滚」两节（`R048` / `R049`）。
- 根文件补齐：`.editorconfig`（utf-8 / LF / 末尾换行 / Markdown 不 trim 行尾）与 `.gitattributes`（`* text=auto eol=lf` + 二进制判定），对应 `R015` / `R016`。仓库 blob 本来就是 LF（114 个文件），所以这次只声明、不重归一化。
- `NOTICE`：Apache-2.0 的著作权人声明（`Copyright (c) 2026 ArtomYuan`）——`LICENSE` 正文是协议文本，不写具体权利人，对应 `R027`；README 中英两版的许可指针同步指向它。
- `docs/HANDOFF.template.md`：交接快照字段模板（实例只存内网 docs 树，不进公开库）。
- `tools/security/scan_identifiers.py` + `make security-scan`：推送前硬门禁（标识与凭据扫描，占位命名空间白名单，输出脱敏）。

### 变更
- `docs/index.md`：新增「我想知道这个库是怎么被管理的」一节，指向 `AGENTS.md`、`docs/adoption.md`、`ARCHIVE.md`、`ROADMAP.md` —— 治理文档此前在索引里没有入口。
- `CHANGELOG` 自身 `[Unreleased]` 的测试计数改为不写死：E3-min 实为测试 **+7 项**，项数以 `make engine-test` 输出为准（`release/no-stale-numbers`，旧 `R066`）。
- `README.md` / `README.en.md`：三处会过期的计数改为指向**唯一事实源**——单测项数指向 `make engine-test` 的输出，ADR 范围指向 `docs/decisions/README.md` 索引。对应 `release/no-stale-numbers`（旧 `R066`）：这类计数"在下一个 PR 之后就不成立"，写死在对外文档里必然腐烂。
- ADR-0015（后端选型与 trace 提取）草案入库（status=proposed，随 TASK-001 开工定稿）。
- `.gitignore` 追加 9 条个人 agent 配置模式（`.claude/settings.local*.json`、`CLAUDE.local.md`、`*.local.md`、`.dsh/*.local.*`、`.env`、`.env.*`、`.venv/`），对应 `layout/ignore-agent-personal`（旧 `R036`，must）—— 见 PR #1。
- 知会：协作规则母本已移至 `ArtomYuan/agent-governance`（private）；本库 `AGENTS.md` 为母本派生实例，母本变更经其 §9 流程传导。
- CHANGELOG 纪律正式生效：新条目只进 `[Unreleased]`，已发布段落冻结（本条即首条示范；此前 v0.2.0–v0.4.0 段落为当时直接落版，自本日起冻结）。
- 提交身份规则：author=所有者，committer=Agent 身份，Agent 参与以 `Assisted-by:` trailer 记录（不用 Co-authored-by）。
- `AGENTS.md`：按 `agent-ready-repo-spec` 3.1.0 增补五节——语言约定（§10）、命令（§11）、提交约定（§12）、禁区（§13）、不可信输入（§14），对应 `R042` / `R031` / `R041` / `R032` / `R045`；同时修正 §3.4 里失效的 `docs/decisions/0014` 引用（`R037`）。新节只追加、不重排旧编号，§3.2 / §5.1 / §5.3 / §9 的既有引用全部有效。
- 文档账目修正：`docs/INDEX.md` → `docs/index.md`（大小写，`R022`）；`[Unreleased]` 不再写死测试计数（`R066`）；`README` 中英的 `tools/` 数量改成按用途描述（原「39 个」把 `security/scan_identifiers.py` 也算进去了）；`docs/decisions/README.md` 补 0015 行、`ARCHIVE.md` 给 `v0.1-lab` 标 Superseded（`R068`）。
- 提交身份改造：`author` / `committer` 改为 `KujiraAgent[bot] <357582985+KujiraAgent[bot]@users.noreply.github.com>`，人类署名改为正文 `Co-authored-by: ArtomYuan <8846758+ArtomYuan@users.noreply.github.com>`；`AGENTS.md` 新增 §15，§4 与 §12 的旧口径改为指针。2026-11-12/13 的 4 个本地身份提交只记录、不改写。
- `docs/adoption.md`：采用记录升到 `specVersion` **3.1.0**（3.0.0→3.1.0 判据零变化，重签）；未满足的 `should` 逐条写成书面偏离（R005 / R060 / R044），已清空的「已排期」表换成「本轮落地」表；设置表补 Release 行与「批准数 0 = 平台不强制」的说明。`docs/index.md` 的入口描述同步；**目标档位 L2 由 @ArtomYuan 于 2026-11-29 确认**，L1/L3 的取舍理由记在决定表第 1 行。顶部写入**符合性声明**（3.1.0 / L2，两处偏离指向「未采用」，`specVersion` 升号自动作废）。

## [v0.4.0](https://github.com/ArtomYuan/strix-hybrid/compare/v0.3.0...v0.4.0) (2026-11-12)

### 新增
- `engine/core/placement/cache.py`：LRU 字节预算专家缓存 + 命中/未命中/驱逐/提升计数器 + 预算扫描（E1）。
- `engine/loader/slabs.py`：mmap 字节段读取 + 放置不变性断言（E1a：tight/loose 两套计划下 3072 个专家单元 sha256 全等）。
- `engine/cli/run_sim.py`：同一模型不同量化之间的 A/B 预算扫描；每行报告显式携带 `trace_source`。
- E1 测试 11 项（总计 27 项）；olMoE 真件分支（`ENGINE_GGUF_MOE` / `ENGINE_GGUF_MOE_ALT`）。

### 实测
- 真 checkpoint 非均匀性成立：olMoE q4_k_m 专家 = Q4_K×2560 + Q6_K×512（spread 1.458），q2_k = Q2_K×2048 + Q3_K×1024（spread 1.310）；两个真件 E0 闸门 PASS。
- 固定预算下小专家命中率更高（合成 trace，口径随行标注）：zipf@0.25 GiB 57.04%→64.70%（常驻 195→345 单元）；uniform@2 GiB 48.00%→64.46%；hotset@0.25 GiB 26.27%→42.75%。2 GiB×zipf 出现工作集平台（79.87% 封顶）。

### 变更
- ROADMAP：E1 拆为 E1a（完成）/ E1b（输出逐 token 不变闸门，挂 E3 后端）；engine/README 已知缺口改写（GSQ-RCO 特定配方仍缺，现象已实测）。

## [v0.3.0](https://github.com/ArtomYuan/strix-hybrid/compare/v0.2.0...v0.3.0) (2026-11-10)

### 新增
- `engine/`：GGUF/GSQ-RCO 逐张量加载（`engine/loader/`）、Placement 规划（`engine/core/placement/`）、命令行（`engine/cli/scan_gguf.py`）。
- E0 闸门 `gate()`：张量数、offset 对齐、段不重叠不出界、文件结尾落在 alignment 余量内、`Σ 模型字节 == Σ 观测段字节`；Placement 侧 `Σ assigned == Σ tensors`。
- 合成件单测 16 项：6 种量化类型、两组不同类型/体积的专家（688 128 B vs 1 114 112 B），断言"预算固定时小专家优先常驻"（ADR 0010 + 0012 的机制断言）。
- `make engine-test / engine-gate / engine-plan`。

### 变更
- ROADMAP 的 E0 标记 COMPLETE，并记录真实件闸门结果与诚实缺口（LAN 上暂无 GSQ-RCO 件）。

### 修复
- 无张量的 GGUF（llama.cpp 的 `ggml-vocab-*.gguf`）不再被误判为截断：这类文件没有数据段也不补齐。

### 实测
- 单测在 py3.12 / py3.14（两台机器）全部 OK；6 个真实 GGUF 全部 GATE PASS；ROCmFPX 件（自定义类型 id 101）按要求被拒绝并报 ADR 0011。

## [v0.2.0](https://github.com/ArtomYuan/strix-hybrid/compare/engine-base-2026-11...v0.2.0) (2026-11-10)

### 新增
- 新增 `ARCHIVE.md`：实验记录外移去向、锚点对照表、重写与脱敏做了什么、旧副本必须重克隆的告示。
- 新增 ADR 0009–0014：NPU 不进第一版关键路径、GSQ-RCO 作为调度输入信号、抛弃 ROCmFPX、双机 EP 零通信分片、不给 Strata 加双机、仓库治理与实验数据外移。
- 新增 `README.en.md` 与 `CHANGELOG.en.md`（对外公开库中英双版）。

### 变更
- 仓库定位由「实验记录库」重定位为「独立调度引擎 + 可替换计算后端」；README、ROADMAP 全部按新定位重写。
- 实验数据从**全部历史**移除：提交 174 → 106、受控文件 358 → 68、pack 2.51 MiB → 444 KiB。
- 全部历史 blob 与提交信息完成脱敏（内网地址 / 主机名 / 账号与家目录），与拆分在同一次 `git filter-repo` 内完成。

### 移除
- `bench/`（279 文件：evidence 210 + npu 43 + golden + 脚本）、`docs/devlog/`（25）、`docs/bench/`（9）、脱敏映射表 `docs/REDACTION.md`、根目录 ELF 产物 `sx-info` → 全部迁至私有归档库 `ArtomYuan/strix-hybrid-experiments`。
- tag `v0.1-lab`（原实验锚点）从本库删除，改由归档库保真提供。

### Breaking Changes
- **历史已重写**，所有旧克隆必须删除后重新 clone，不可 `git pull`（`pull` 会把未脱敏旧历史合并回来）。
- 旧锚点 `v0.1-lab → 320e462`、最终提交 `ba68a44` 在本库不再可达；对照与取回方式见 `ARCHIVE.md`。
- 新锚点：`engine-base-2026-11`（重写后历史头）、`v0.2.0`（本次文档重定位）。

## v0.1.0-lab (2026-10-30)

- 2026-10 实验结题状态：端到端 2.80 s、首 token 444、28 层输出 md5 恒定、58 项离线 selftest。
- 原样快照与逐轮记录见归档库分支 `snapshot-2026-10`（174 提交，未脱敏）与 tag `v0.1-lab`。
- 该版本在 v0.2.0 的历史重写中不再具有本库内的 SHA；取回方式见 `ARCHIVE.md`。
