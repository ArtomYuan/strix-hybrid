[English](CHANGELOG.en.md) | [简体中文](CHANGELOG.md)

# 更新日志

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
