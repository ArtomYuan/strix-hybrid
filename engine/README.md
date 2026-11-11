# engine/ — 已落地的部分（E0）

ROADMAP 见根目录 [ROADMAP.md](../ROADMAP.md)。这里只有 E0 的东西：**GGUF/GSQ-RCO 逐张量加载** 与 **Placement 规划**。
`parallel/`（TP/EP）与 `backend/`（ggml 适配）按 E3/E4 落地，目前不存在——不要在这里找。

## 模块

```text
engine/loader/quanttypes.py   ggml 类型表（block_size, type_size）→ 每根张量的精确字节数；非标准类型直接拒绝
engine/loader/gguf.py         GGUF v2/v3 头 + KV + 张量信息表解析；gate() = E0 闸门
engine/loader/gsq_rco.py      调度单元：把 bulk 3-D 专家张量按 expert 切成字节段；非均匀性报告
engine/loader/slabs.py        mmap 字节段读取器 + 字节不变性断言（E1a）
engine/core/placement/plan.py 成本模型：hotness/bytes 排序，VRAM → RAM → SSD，记账必须精确
engine/core/placement/cache.py LRU 字节预算专家缓存 + 命中/未命中/驱逐/提升计数器 + 预算扫描
engine/cli/scan_gguf.py       命令行：跑闸门、出计划、写 json/md
engine/cli/run_sim.py         命令行：同一模型不同量化的 A/B 预算扫描（trace 来源显式标注）
engine/tests/                 合成 GGUF + olMoE 真件断言，共 27 项（16 E0 + 11 E1）
```

依赖：只用标准库。任何有 `python3` 的机器都能跑（实测 py3.12 与 py3.14）。

## 怎么跑

```bash
make engine-test                                  # 或 python3 -m unittest discover -s engine/tests -t .
python3 -m engine.cli.scan_gguf 某个.gguf --vram 24 --ram 96 --json plan.json
python3 -m engine.cli.scan_gguf 某个.gguf --gate-only     # 只要闸门结论；退出码 0=过
python3 -m engine.cli.run_sim A.gguf B.gguf --trace zipf --budgets 0.25,0.5,1,2 --md sim.md
#   A/B = 同一模型两种量化；trace 按单元序号生成、种子固定，两个文件吃到完全相同的访问形状
# 真件测试：ENGINE_GGUF_MOE=…q4_k_m.gguf ENGINE_GGUF_MOE_ALT=…q2_k.gguf（olMoE 测试资产放在
#   内网机 ~/models/gguf/olmoe-e1/，权重不进 git：allenai/OLMoE-1B-7B-0924-GGUF，Apache-2.0）
```

退出码：0 闸门通过；1 记账/结构不精确；2 读不了（不是 GGUF、版本不支持、或含非标准张量类型）。

## E0 闸门是什么

ROADMAP 里的定义：**同一根权重文件，计划表里预测的字节合计必须与文件逐张量完全吻合，不许四舍五入。**
落成可执行检查就是 `engine/loader/gguf.py:gate()`：

1. 张量根数 == 头里的 `n_tensors`；
2. 每根张量的 offset 满足 `general.alignment`；
3. 段不重叠、不出界；
4. 文件结尾落在最后一段之后的 alignment 余量内（少了=截断，多了一整块=有来路不明的尾巴）；
   无张量的文件（llama.cpp 的 `ggml-vocab-*.gguf`）没有数据段也不补齐，按原样接受；
5. `Σ 模型算出的张量字节 == Σ 观测到的段字节`（信模型，不信文件；Placement 的 `Σ assigned == Σ tensors` 同样必须精确）。

## 实测（2026-11-10，三台机）

| 检查 | 机器 / 解释器 | 结果 |
|:--|:--|:--|
| 单测 16 项（含 `skipped=1`：需要 `ENGINE_GGUF_SAMPLE`） | Windows py3.12 / host-as py3.14.4 / host-b py3.14.4 | **OK** ×3 |
| `ggml-vocab-gemma-4.gguf`（0 张量，15 776 467 B 纯元数据） | host-as | GATE PASS（padding 0） |
| `bge-small-en-v1.5-f16.gguf`（197 张量，66 547 200 B） | host-as | GATE PASS |
| `Qwen3-Embedding-0.6B-bf16.gguf`（310 张量，1 191 684 096 B） | host-as | GATE PASS |
| `Qwen3-1.7B-f16.gguf`（311 张量，4 063 727 616 B） | host-as | GATE PASS |
| `jina-reranker-v3.5-BF16.gguf`（310 张量，1 192 230 912 B） | host-b | GATE PASS |
| `mmproj-Ornith-1.5-35B_BF16.gguf`（334 张量，902 802 368 B） | host-b | GATE PASS |
| `Ornith-1.5-35B-A3B_Q4_0_ROCMFP4_FAST.gguf`（18.9 GB） | host-b | **按要求拒绝**：`tensor type id 101 is not readable … see ADR 0011`（rc 2） |
| `Qwen3-1.7B-gptq8.sx`（实验期旧容器格式） | host-b | **明确拒绝**：不是 GGUF |

拒绝不是失败：ROCmFPX 系文件用自定义张量类型（实测 id **101**），加载器宁可报错也不猜尺寸——这正是 [ADR 0011](../docs/decisions/0011-drop-rocmfpx.md) 的执行点。

## E1 实测（2026-11-12，内网机 + olMoE 真件）

**真 checkpoint 的非均匀性是实测到的，不再只有合成证据。** allenai/OLMoE-1B-7B-0924-GGUF（16 层 × 64 专家
× 3 投影 = 48 根 bulk 专家张量 → 切片成 **3072 个专家字节段单元**）：

| 文件 | 专家类型构成 | 单元字节 min/max | spread | E0 闸门 |
|:--|:--|--:|--:|:--:|
| `…q4_k_m.gguf`（4.21 GB） | Q4_K ×2560 + Q6_K ×512 | 1 179 648 / 1 720 320 | 1.458 | PASS |
| `…q2_k.gguf`（2.56 GB） | Q2_K ×2048 + Q3_K ×1024 | 688 128 / 901 120 | 1.310 | PASS |

**A/B 预算扫描（同一访问形状，只差每专家字节；LRU；trace 全部为合成、已标口径）**：

| trace（8000 次访问, seed=13） | 预算 | q4_k_m 命中率 | q2_k 命中率 | Δ（百分点） | 常驻单元 1.27 GB→2.39 GB 档 |
|:--|--:|--:|--:|--:|--:|
| zipf s=1.0 | 0.25 GiB | 57.04% | **64.70%** | +7.66 | 195 → 345 |
| zipf s=1.0 | 0.5 GiB | 66.96% | **73.82%** | +6.86 | 401 → 698 |
| zipf s=1.0 | 1 GiB | 75.46% | **79.67%** | +4.21 | 830 → 1406 |
| hotset 0.2/0.9 | 0.25 GiB | 26.27% | **42.75%** | +16.48 | 207 → 344 |
| uniform | 2 GiB | 48.00% | **64.46%** | +16.46 | 1683 → 2828 |

字节口径命中率同向（zipf 0.25 GiB：62.84% → 67.75%）。2 GiB×zipf 出现平台：工作集耗尽后两者同为
79.87%——预算收益只到工作集大小为止，这条本身就是给 E2 的输入。

**E1a 数据字节不变性（真件实测）**：tight（1 MiB+1 MiB 计划）与 loose（16 GiB+64 GiB 计划）两套放置下，
olMoE 3072 个专家单元的 mmap sha256 逐单元全等——放置决策改变谁常驻，不改变任何字节；
48 根 bulk 张量的切片首尾相接、总量精确等于张量字节（合成件上同样断言，27 项全绿，内网机 5.0 s / Windows 0.6 s）。

## 已知缺口（诚实记录）

1. **GSQ-RCO 配方的件仍然没有**（两台机全盘检索只有系统噪音）。但缺口已经缩小成"特定配方缺席"：
   现象层面（同一 checkpoint 内专家字节不均）已在 olMoE 的 K 系混量上实测（spread 1.31–1.46）。
   真 GSQ-RCO 件到位后只需重跑闸门与扫描，代码不用改。
2. **hotness 目前全是合成 trace**（zipf/hotset/uniform，种子固定、口径写进每行报告）。
   真路由器 trace 需要能跑前向的引擎——挂在 E1b/E3：E1 的"输出逐 token 不变"闸门同样推迟到
   ggml 适配后端存在时验收（ROADMAP 已把 E1 拆成 E1a/E1b）。
3. olMoE 测试资产放在内网机 `~/models/gguf/olmoe-e1/`（约 6.8 GB，Apache-2.0）；权重不进 git，
   复现命令写在上面。

## 下一步（E1b → E2 → E3）

E1 的机制部分已经量完（上表）。E1b 要的是把"合成 trace"换成"真路由 trace"、把"字节不变"升级成
"输出 token 逐字节不变"——两者都依赖 `engine/backend/`（ggml 适配层）。所以下一步按 ROADMAP 是
E3 的最小前向切片（单机、llama.cpp 后端、olMoE），拿到真 trace 后 E2 的闸门数字直接复用这套扫描。

## E3-min 离线件（2026-11-12 铺路，TASK-001 待开工）

真前向还没跑（诚实声明——runner 卡在 `.tasks/TASK-001.md`，等指令+代理窗口），但**消费端已全部就位**：

- `engine/backend/trace.py`：路由 trace 协议 v0（JSONL，一 token×一层×一行；ADR-0015 附件 A）——严格校验、
  per-layer 画像（top1 份额/90% 覆盖所需专家数/top5）、`build_hotness()` 把真 trace 变成 `load_stats` 兼容热度图；
- `engine/backend/adapter.py`：runner 契约（llama-cli 子进程 + `MOE_TRACE` 开关约定；只组命令、不声称执行过）；
- `engine/cli/trace_stats.py`：`trace × model → hot.json + profile.md`，`trace_source=measured:*` 从这进入所有下游报告；
- 测试 +4 项（共 31）验证协议、映射与贯通——全部在协议级真跑，只等真数据灌入。

TASK-001 完成那一刻：`scan_gguf --stats hot.json` 与 `run_sim` 的 measured 变体直接复用今天这套管道，E1b/E2 的
"measured" 半边当场补齐——管道风险已清零，剩下的只是 fork 侧捕获（子卡 001a-c）。
