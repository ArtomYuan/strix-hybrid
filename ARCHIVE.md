# ARCHIVE — 实验记录已外移，本库只做引擎

`strix-hybrid` 在 2026-10 是一份**实验记录库**（AMD Strix Halo / Ryzen AI MAX+ 395 上自写 NPU+GPU 异构推理引擎的全过程）。
2026-11-10 起，本库重定位为**独立推理引擎库**，实验记录整体搬到私有归档库。

| 项 | 值 |
|:--|:--|
| 归档库 | [`ArtomYuan/strix-hybrid-experiments`](https://github.com/ArtomYuan/strix-hybrid-experiments)（**private**，未脱敏，保真） |
| 归档库 `master` | 只含实验路径（`bench/`、`docs/devlog/`、`docs/bench/`、`docs/REDACTION.md`、`sx-info`），重写后 155 提交 / 290 文件 / 2.28 MiB |
| 归档库 `snapshot-2026-10` | **原样 174 提交**（`ba68a44…`），内容与重写前逐字节一致，未脱敏 |
| 归档库 tag `v0.1-lab` | 原锚点保真：tag object `d9f6d50ab0…` → commit `320e462a…` |
| 归档库 tag `experiment-2026-10` | 完整快照，annotated，指向 `snapshot-2026-10` 头（`ba68a44…`） |
| git bundle 原样副本 | 内网两处：Windows 工作机 `repo/strix-hybrid-pre-rewrite.bundle`、AgentServer `~/agent-workspace/archive/`（2 587 686 B，`bundle verify` 已校验） |
| 本库当前锚点 | tag `engine-base-2026-11`（= 重写后历史头 `d66d1ca…`）、`v0.2.0`（文档重定位提交） |

## 本库历史重写了什么

| 动作 | 结果 |
|:--|:--|
| 实验路径从**全部历史**移除（`git filter-repo --invert-paths`，不是 `git rm`） | 提交 174 → 106（空提交按 filter-repo 默认裁剪），文件 358 → 68，pack 2.51 MiB → 444 KiB |
| 全部历史 blob 与提交信息脱敏（同一次重写内完成，只产生一套新 hash） | 内网地址 → `10.0.0.x`、主机名 → `host-a` / `host-b` / `host-as`、账号与家目录 → `user`；复扫 237 blob / 106 提交信息 / 全部路径：**0 命中** |
| 脱敏映射表本身从公开库移除 | 映射表 `docs/REDACTION.md` 只存在于归档库——公开它等于把脱敏反向解密 |
| 旧锚点 tag 从本库删除 | 远端 refs 现在只有 `refs/heads/master` 与两个新 tag；旧链在主库无任何 ref 可达 |
| 凭据扫描 | 全历史（含 3 个 `runs.tar.gz` 内 791 个条目）无 token/密钥类泄露；`docs/REDACTION.md` 的扫描表命中是模式字符串自身，误报 |

> 重写残留窗口：force-push 后 GitHub 对不可达对象仍会按旧 SHA 保留一段时间（`ba68a44…`、`320e462a…` 曾实测仍可访问）。
> 在意即刻清除就走 GitHub Support / 私密安全报告，附旧 SHA 清单；不做也不影响"新克隆看不到内网拓扑"这个目标。

## 公开可读的关键测量结论（数字带口径，原始日志在归档库）

```text
端到端     短 prompt n=3  2.80 s（prefill 2.69 / decode 0.11）；真 512-token prompt 3.51 s
           十轮优化 33.7 s → 2.80 s（−92%），首 token 恒为 444，28 层输出 md5 be1edcc7… 逐字节未变
同机对照   llama.cpp ROCm（F16, GPU）  prefill 3646 tok/s、decode 49.2 tok/s
           本引擎（NPU INT8 + 3 limb） prefill  198 tok/s、decode   43 tok/s   → GPU 预填快 18 倍
算力上限   NPU INT8 GEMM 7.72 TFLOPS vs GPU 46.18 TFLOPS；NPU 单 core MAC 1.106、带 DMA GEMM 0.431
宿主开销   逐位 CRC32 13.2 s/请求；scratch 1 MiB×16128 次 672 ms → 0.09 ms；pack 1.35 GiB 重读 → mmap 1 ms
           attention 查询分块 459 → 185 ms；常驻 decode 固定段 0.705 → 0.077 s；微 tile 32³ → 64³ npu 1994 → 1446 ms
服务形态   HTTP 127.0.0.1:8088（OpenAI 兼容子集 + SSE），吞吐上限 ≈ 0.36 req/s（单 prefill 串行）
测试       58 项 selftest（54 pass / 4 skip），离线可跑，不依赖第二台机器
否决       XRT 2.25 全 ELF / 2.27 上游 / 2.21 降级均不可用；并发实测为负收益
```

## 取回归档库（需私有库权限）

```bash
git clone https://github.com/ArtomYuan/strix-hybrid-experiments.git
cd strix-hybrid-experiments
git checkout snapshot-2026-10    # 2026-10-30 结题时的原样状态（174 提交）
# 或只取实验产物：git checkout master（已按路径拆好）
# 原样 bundle（含全部旧 SHA）：见上表两处内网副本，或归档库 Release 附件
```

旧副本（任何在 2026-11-10 之前克隆过本库的机器）**必须删除后重新 clone**，
否则一次 `git push` 就会把未脱敏的旧历史推回公开库。

## 可见性状态（2026-11-10 08:5x）：临时 private

止血措施已执行：本库临时设为 **private**。原因不是内容问题，而是 GitHub 端处置——
历史重写并 GC 之后（库存储已从 2616 KB 降到 462 KB、新克隆里已无旧对象），
按旧 commit SHA 的读取仍对**外部人**开放（`/commits/<旧sha>`、`/contents/bench/evidence?ref=<旧sha>`、
`raw.githubusercontent.com/…/<旧sha>/docs/REDACTION.md`、`codeload.github.com/…/tar.gz/<旧sha>` 均 200，
最后一条等于把旧工作树整包 1 975 728 B 递出去）。翻 private 后同一批端点外部全部 404（实测），
owner 侧按 SHA 仍 200，直到 GitHub 完成对象级清除。

**设回 public 的条件**：GitHub 支持确认对象已清除（或我们实测 owner 侧那四条也返回 404）之后再设回。
在那之前不要设回——设回即等于把那四条路重新打开。
