[简体中文](README.md) | [English](README.en.md)

# strix-hybrid — 独立调度引擎 + 可替换计算后端

**定位（2026-11-10 起）**：一个**独立推理引擎仓库**——自己写调度、通信与量化感知加载，
计算后端可替换（第一版复用 ggml / llama.cpp 的算子与后端）。
不是从零写算子，也不是在某一个既有代码树上打补丁。

这个库原来是 2026-10 的一份实验记录库（AMD Strix Halo / Ryzen AI MAX+ 395 上自写 NPU+GPU 异构引擎的全过程）。
实验记录、原始日志、测量脚本已整体外移到私有归档库，本库只留引擎与决策依据：见 **[ARCHIVE.md](ARCHIVE.md)**。

## 三个核心模块

| 模块 | 职责 |
|:--|:--|
| **Placement Engine** | 按专家/张量的量化类型、字节体积、热度，决定驻留 VRAM / RAM / SSD |
| **Hybrid Parallel Scheduler** | MLA/Attention 走 TP=2 跨机 AllReduce；MoE 专家走 EP，先查本地专家缓存，未命中再 All-to-All |
| **GSQ-RCO-Aware Loader** | 逐张量解析 GGUF 量化类型，把类型与体积作为输入喂给 Placement Engine |

## 边界（都是量出来的结论，不是偏好）

- **NPU 不进第一版关键路径**：同机实测 GPU 预填比 NPU 路径快 18 倍（3646 vs 198 tok/s）。见 [ADR 0009](docs/decisions/0009-npu-off-v1-critical-path.md)。
- **GSQ-RCO 的非均匀量化是调度输入信号**，不是加载器"兼容一下"就完事的格式。见 [ADR 0010](docs/decisions/0010-gsq-rco-as-scheduling-signal.md)。
- **抛弃 ROCmFPX**：双机场景下格式锁定与维护风险被放大；GSQ-RCO-GGUF 是标准 GGUF，天然兼容。见 [ADR 0011](docs/decisions/0011-drop-rocmfpx.md)。
- **双机 EP 起步用零通信专家分片 + 本地优先路由**，不做全动态细粒度 EP。见 [ADR 0012](docs/decisions/0012-two-box-ep-zero-comm-sharding.md)。
- **不给 Strata 加双机支持**：它的设计基因是单机内资源分层，跨机是非目标。见 [ADR 0013](docs/decisions/0013-not-on-strata.md)。

关键测量数字（带口径）都收在 [ARCHIVE.md](ARCHIVE.md) 的结论表里；原始日志与逐轮过程在归档库。

## 库里现在有什么

```text
src/ include/         2026-10 实验留下的引擎骨架（.sx 容器加载、KV、NPU 后端接口）——将被新引擎替换或复用为后端适配层
tools/                实验期工具（引擎子进程、selftest、打包与转换脚本）+ `security/scan_identifiers.py`（推送前标识扫描），面向 395（HIP gfx1151 + XRT）
Makefile              构建上述骨架；通用 GPU 路径由 ggml 适配层提供，不在这里
engine/               E0+E1+E2+E3-min 已落地并实测：加载/Placement/LRU 缓存计量/字节不变性/真路由 trace（45,855 条 / 16 层与 21,277 条 / 48 层）+ 命令行 + 单测（项数以 `make engine-test` 输出为准）；实测表见 engine/README.md
docs/decisions/       ADR 0001–0018：架构决策与依据（索引见 docs/decisions/README.md；第一版只读 0009–0014 就够）
docs/LESSONS.md       实验期的结论、口径与被否决的路
ARCHIVE.md            实验记录外移的去处、锚点对照、重写与脱敏做了什么
ROADMAP.md            引擎阶段计划（E0–E4，每阶段一个可测闸门）
```

`engine/loader`、`engine/core/placement`（plan+cache）、`engine/cli`、`engine/tests`、`engine/backend/{trace,adapter}`（[ADR 0015](docs/decisions/0015-e3min-backend-trace.md) 的消费端）**已经落地**；
`engine/parallel/{tp,ep}` 尚未创建，TP/EP 的机器侧在 `tools/runner/`（R1/R2 过闸门，E3 双机速度判据未过，见 [ROADMAP.md](ROADMAP.md)）。

```bash
make engine-test                                    # 纯标准库；通过项数以输出为准
python3 -m engine.cli.scan_gguf 你的.gguf --vram 24 --ram 96 --json plan.json
# A/B 与真 trace 消费要两个真件：ENGINE_GGUF_MOE=q4_k_m ENGINE_GGUF_MOE_ALT=q2_k
#   权重不进 git；取件与校验的复现命令见 engine/README.md 的「真件资产」一节
```

## 提交前必须做的一件事

按本组规范，**凭据、内网拓扑、本地 docs/skills 不进任何 GitHub 库（含私有库）**，push 前由本地
pre-push hook 跑 gitleaks 增量扫描（全历史扫描用 `gitleaks-check.sh -full`）。
本库历史已做过一次全量脱敏，但**脱敏只保护历史**——新提交仍然要扫，别把内网地址写回来。

更新记录见 [CHANGELOG.md](CHANGELOG.md)。许可证见 [LICENSE](LICENSE)（Apache-2.0），著作权人见 [NOTICE](NOTICE)。

**协作规则**：仓库根目录 [AGENTS.md](AGENTS.md)（人与 Agent 共用边界；含不可逆操作审批清单与 `make security-scan` 硬门禁）。交接快照模板见 [docs/HANDOFF.template.md](docs/HANDOFF.template.md)。
