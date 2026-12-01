> **归档说明（2026-11-10）**：`docs/devlog/`、`docs/bench/`、`bench/evidence/` 已整体移到私有归档库 [`strix-hybrid-experiments`](https://github.com/ArtomYuan/strix-hybrid-experiments)（需仓库权限）。下面指向这些路径的链接已改为归档库绝对地址；本库只留引擎、结论与 ADR。总说明见 [ARCHIVE.md](../ARCHIVE.md)。

# 索引 — 按主题找东西

本仓库原先按时间（`docs/devlog/`，现已外移到归档库）组织，那是过程记录的自然形态，但不适合查阅。
这份索引按**问题**组织：想知道什么，去哪一篇。

---

## 我想知道"最后结论是什么"

- [`LESSONS.md`](LESSONS.md) — 结论、口径、被证伪的假设、踩坑清单、方法论

## 我想知道这个库是怎么被管理的

| 文档 | 内容 |
|:--|:--|
| [`AGENTS.md`](../AGENTS.md) | 人与 Agent 共用的协作规则：修改边界、不可逆操作审批清单、身份与归属、安全基线、门禁位置 |
| [`adoption.md`](adoption.md) | `agent-ready-repo-spec` 3.1.0 采用记录：目标档位、未采用项与理由、平台设置（含"谁能改"）、复审日期 |
| [`ARCHIVE.md`](../ARCHIVE.md) | 实验记录外移的去处、锚点对照、历史重写与脱敏做了什么 |
| [`ROADMAP.md`](../ROADMAP.md) | 引擎阶段 E0–E4 与各阶段闸门 |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | 贡献流程：分支模型、提交格式、PR 流程、评审响应时间 |
| [`SECURITY.md`](../SECURITY.md) | 支持版本、私密漏洞上报、响应时限、影响分级 |

## 硬件与 NPU 路线（背景资料，不在 v1 关键路径上）

| 文档 | 内容 |
|:--|:--|
| [`bench/p0-npu-gemm.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/bench/p0-npu-gemm.md) | NPU INT8 GEMM 首次微基准、XRT/IRON 可用性 |
| [`bench/p0c-single-core.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/bench/p0c-single-core.md) | 单 core 口径下的上限 |
| [`setup/npu-bringup.md`](setup/npu-bringup.md) | NPU 工具链 bring-up：两处必踩的坑 + 唯一的冒烟判据 |
| [`npu/xclbin-build.md`](npu/xclbin-build.md) | xclbin 的重建配方与"什么算重建成功"的判据 |
| [`npu/xrt-free-runtime.md`](npu/xrt-free-runtime.md) | 不走 XRT 的直连 DRM 路线（研究分支，未落地） |

## NPU 的性能到底能到多少

| 文档 | 内容 |
|:--|:--|
| [`devlog/2026-10-29-npu-unfreeze.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-29-npu-unfreeze.md) | 解冻 kernel 线：固定开销占比、8 列、M 叠 limb、down 流水 |
| [`devlog/2026-10-30-npu-ceiling.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-npu-ceiling.md) | 形状扫描 + 设计阅读：2.06 TFLOPS 是形状上限还是架构上限 |
| [`devlog/2026-10-30-tile64-4rows.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-tile64-4rows.md) | 微 tile 换到 64³；同时更正"48 core"的误读 |

## 时间都花在哪了（宿主侧）

| 文档 | 内容 |
|:--|:--|
| [`devlog/2026-10-28-host-split-decode.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-28-host-split-decode.md) | `host_other` 拆成 io / residual / alloc / misc；decode 曲线 |
| [`devlog/2026-10-28-scratch-alloc.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-28-scratch-alloc.md) | 每 call 分配 1–2 MiB scratch：672 ms → 0.09 ms |
| [`devlog/2026-10-29-vector-acc-quant.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-29-vector-acc-quant.md) | acc/quant 向量化：如何保持位等价（`lround` 语义陷阱） |
| [`devlog/2026-10-29-pack-mmap.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-29-pack-mmap.md) | 每请求重读 1.35 GiB 打包权重 → mmap |

## decode 这条路

| 文档 | 内容 |
|:--|:--|
| [`devlog/2026-10-30-decode-fixed-cost.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-decode-fixed-cost.md) | 0.79 s 固定段的六项拆分（GGUF 载入占 63%） |
| [`devlog/2026-10-30-resident-decode.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-resident-decode.md) | 常驻 decode server：0.705 → 0.077 s（n=3） |
| [`devlog/2026-10-30-attention-tiling.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-attention-tiling.md) | HIP attention 查询分块：459 → 185 ms |

## 和现成引擎比，差距多少

- [`devlog/2026-10-30-gpu-baseline.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-gpu-baseline.md) — 同机 llama.cpp：pp512 3646 tok/s、tg32 49.25 tok/s

## 调度、服务、并发

| 文档 | 内容 |
|:--|:--|
| [`devlog/2026-10-26-scheduler.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-26-scheduler.md) | PD 分离 worker、队列、取消、metrics 的第一版设计 |
| [`devlog/2026-10-30-sx-server.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-sx-server.md) | HTTP 服务封装（OpenAI 兼容子集 + 生命周期） |
| [`devlog/2026-10-30-concurrency-streaming.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-concurrency-streaming.md) | 并发可行性实测（结论：负收益）、口径统一、SSE 流式 |

## 正确性：我们怎么知道结果是对的

| 文档 | 内容 |
|:--|:--|
| [`devlog/2026-10-28-crc32-verify.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-28-crc32-verify.md) | 逐位 CRC32 的代价与校验戳的盲区 |
| [`devlog/2026-10-30-selftest-golden.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-selftest-golden.md) | 离线 golden 参考：测试链不再依赖第二台机器 |
| [`devlog/2026-10-30-delivery-chain.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/2026-10-30-delivery-chain.md) | 交付链四步 + 读数三要素（防"看起来对"的错读数） |

## 原始证据（数字从哪来）

- [`bench/evidence/`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/bench/evidence/README.md) — 六轮的原始日志、md5 基线、A/B 输出、测量脚本。
  文档里的每个数字都能在那里找到对应的原始产物；索引见该目录的 README。

## 逐轮过程（按时间，未修改）

- [`devlog/README.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/README.md) — 全部 devlog 的日期索引
- [`devlog/handoff-20261026.md`](https://github.com/ArtomYuan/strix-hybrid-experiments/blob/master/docs/devlog/handoff-20261026.md) — 中途交接文档（含当时的 Next 列表，保留原样）

## 架构决策（ADR）

[`decisions/`](decisions/README.md) — 0001 运行时路径、0002 范围与 P0 闸门、0005 `.sx` 格式、
0006 pinned shared arena、0007 NPU 预填池、0008 XRT 版本否决记录。

---

## 读法建议

1. 先读 `LESSONS.md` §1 与 §5，知道结论和"哪些路已经走死了"。
2. 要动手改造这个引擎 → §6 踩坑清单 + `delivery-chain.md`，能省掉最贵的几次白跑。
3. 要做 395 上的新决定（换引擎、加机器、上大模型）→ `gpu-baseline.md` + `npu-ceiling.md`，避免重复推演。
