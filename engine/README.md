# engine/ — 已落地的部分（E0 · E1 · E2 · E3-min）

ROADMAP 见根目录 [ROADMAP.md](../ROADMAP.md)。这里放**有实测证据**的引擎部分：**GGUF/GSQ-RCO 逐张量加载**、
**Placement 规划与专家缓存**、**真路由 trace 的消费端**。
`parallel/`（TP/EP）与 `backend/` 的 ggml 适配不在这里——TP/EP 走 `tools/runner/`（E3 双机，判据未过，见 ROADMAP），
本目录的 `backend/` 只有 trace 协议与 runner 契约。

## 模块

```text
engine/loader/quanttypes.py   ggml 类型表（block_size, type_size）→ 每根张量的精确字节数；非标准类型直接拒绝
engine/loader/gguf.py         GGUF v2/v3 头 + KV + 张量信息表解析；gate() = E0 闸门
engine/loader/gsq_rco.py      调度单元：把 bulk 3-D 专家张量按 expert 切成字节段；非均匀性报告
engine/loader/slabs.py        mmap 字节段读取器 + 字节不变性断言（E1a）
engine/core/placement/plan.py 成本模型：hotness/bytes 排序，VRAM → RAM → SSD，记账必须精确
engine/core/placement/cache.py LRU 字节预算专家缓存 + 命中/未命中/驱逐/提升计数器 + 预算扫描
engine/backend/trace.py       trace 协议 v0（JSONL）：严格校验、逐层画像、build_hotness（E3-min）
engine/backend/adapter.py     runner 契约（命令拼装；不声称执行过）
engine/cli/scan_gguf.py       命令行：跑闸门、出计划、写 json/md
engine/cli/run_sim.py         命令行：同一模型不同量化的 A/B 预算扫描（`--trace` 合成 / `--trace-jsonl` 实测）
engine/cli/trace_stats.py     命令行：`trace × model → hot.json + profile.md`（`trace_source` 从这里进下游）
engine/tests/                 合成 GGUF + 真件断言，共 41 项（16 E0 + 11 E1 + 14 E3 侧：trace 协议 5、分片 checkpoint 5、measured 回放 2、adapter 契约 2；4 项需真件 env）
```

依赖：只用标准库。任何有 `python3` 的机器都能跑（实测 py3.12 与 py3.14）。

## 怎么跑

```bash
make engine-test                                  # 或 python3 -m unittest discover -s engine/tests -t .
python3 -m engine.cli.scan_gguf 某个.gguf --vram 24 --ram 96 --json plan.json
python3 -m engine.cli.scan_gguf 某个.gguf --gate-only     # 只要闸门结论；退出码 0=过
python3 -m engine.cli.run_sim A.gguf B.gguf --trace zipf --budgets 0.25,0.5,1,2 --md sim.md
#   A/B = 同一模型两种量化；trace 按单元序号生成、种子固定，两个文件吃到完全相同的访问形状
python3 -m engine.cli.run_sim A.gguf B.gguf --trace-jsonl 真trace.jsonl --budgets 0.125,0.25,0.5,1,2,4 --md ab.md
python3 -m engine.cli.trace_stats 真trace.jsonl 模型.gguf --json hot.json --md profile.md
# 真件测试/扫描要两个 olMoE 量化件：ENGINE_GGUF_MOE=q4_k_m ENGINE_GGUF_MOE_ALT=q2_k
#   权重不进 git。资产在哪、怎么复现见下面「真件资产」一节。
```

退出码：0 闸门通过；1 记账/结构不精确；2 读不了（不是 GGUF、版本不支持、或含非标准张量类型）。

## 真件资产（不进 git）

两个 olMoE 量化件按 `allenai/OLMoE-1B-7B-0924-GGUF`（Apache-2.0）取，放在**内网机的 `~/models/gguf/olmoe-e1/`**：

```bash
mkdir -p ~/models/gguf/olmoe-e1 && cd ~/models/gguf/olmoe-e1
# HF 仓 allenai/OLMoE-1B-7B-0924-GGUF 的 q4_k_m 与 q2_k 各一个文件；
# 落盘后先比大小再比 sha256，与 HF 的 Content-Length 一致才算取完（半截文件曾被当真件哈希过两次）。
sha256sum ./*.gguf && ls -l ./*.gguf
ENGINE_GGUF_MOE=$PWD/OLMoE-1B-7B-0924-Q4_K_M.gguf \
ENGINE_GGUF_MOE_ALT=$PWD/OLMoE-1B-7B-0924-Q2_K.gguf \
  python3 -m unittest discover -s engine/tests -t .
```

复现命令就是上面那两行；`make engine-test` 在没有这两个 env 时会跳过 4 项（`skipped=4`），跳过不算通过。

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

**证据缺失（逐条对账的结果，照写）。** 这张表是 2026-11-10 实验期的记录，`e3/` 下没有产出它的日志：被引的
`e3/state/r2-g10-gate-{A,B}.txt` 记的是 G10 的**分片**闸门（UD-IQ4_XS / GSQ-RCO 的逐片 `--gate-only`），
`e3/state/r3-local-validate.txt` 记的是 trace 的严格校验（45,855 行 / 16 层），两者都不含这九个文件。九行里
只有 `ggml-vocab-gemma-4.gguf` 的 15,776,467 B 能在 `e3/state/r14-win-gguf-inventory.txt`、
`e3/state/r16-gguf-{A,B}.txt` 的只读盘点里对上；其余八行的 rc 与张量账没有原始文件。所以本表只能当
"当时这么记过"读，不能当可复算的实测表——可复算的是下面 E1 / E2 / E3-min / G10 / G11 五节，它们每行都指得到
`e3/` 下的原始输出。
（本仓库不含这些日志，路径指内网笔记树。）

## E1 实测（2026-11-12，内网机 + olMoE 真件）

**真 checkpoint 的非均匀性是实测到的，不再只有合成证据。** allenai/OLMoE-1B-7B-0924-GGUF（16 层 × 64 专家
× 3 投影 = 48 根 bulk 专家张量 → 切片成 **3072 个专家字节段单元**）：

| 文件 | 专家类型构成 | 单元字节 min/max | spread | E0 闸门 |
|:--|:--|--:|--:|:--:|
| `…q4_k_m.gguf`（4.21 GB） | Q4_K ×2560 + Q6_K ×512 | 1 179 648 / 1 720 320 | 1.458 | PASS |
| `…q2_k.gguf`（2.56 GB） | Q2_K ×2048 + Q3_K ×1024 | 688 128 / 901 120 | 1.310 | PASS |

**A/B 预算扫描（同一访问形状，只差每专家字节；LRU；`trace_source=synthetic:zipf|hotset|uniform`，8000 次访问、seed=13）**：

| trace | 预算 | q4_k_m 命中率 | q2_k 命中率 | Δ（百分点） | 常驻单元 1.27 GB→2.39 GB 档 |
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
48 根 bulk 张量的切片首尾相接、总量精确等于张量字节（合成件上同样断言；当时全量 27 项全绿、内网机 5.0 s /
Windows 0.6 s，现在全量 41 项，项数以 `make engine-test` 输出为准）。

口径与证据（对账后改写）：这张表是**合成 trace**（`trace_source=synthetic:*`），只证明机制与字节账目。
它此前指向 `e3/trace/olmoe-q4km.sim-ab.md` 的"合成版"，但那个文件现在是 **measured 版**（就是上面 E2 节那张表），
合成版的报告在 `e3/` 下已不存在。逐行对账后：`zipf 0.25`、`hotset 0.25`、`uniform 2 GiB` 三行和
"2 GiB×zipf 封顶 79.87%"能在 `e3/state/r21-blob-changelog.md` 的 v0.4.0 段落（命中率在第 340 行、3072 单元
在第 334 行）找到；**`zipf 0.5 GiB` 与 `zipf 1 GiB` 两行、"字节口径 62.84% → 67.75%"这句，`e3/` 下没有任何
文件产出它们 ⇒ 证据缺失**，按规矩标出来，不删也不补数字。全量测试的原始输出仍是
`e3/state/r4-engine-test-B2.txt`。

## E2 实测（measured，2026-12-01）——真路由 trace 换入后的同一张预算扫描

同一条**真决策序列**（olMoE q4_k_m 的 45,855 次路由），逐 token 回放，唯一变量是每专家字节：
q4_k_m 1,179,648–1,720,320 B（专家总 3.90 GB），q2_k 688,128–901,120 B（专家总 2.33 GB）。
`trace_source=measured:olmoe-1b-7b-q4km.clean.jsonl`（由 `trace.py` 强制写成 `measured:<trace 文件名>`）。

| 预算 GiB | q4_k_m 命中率(字节) | q2_k 命中率(字节) | q4_k_m 常驻单元 | q2_k 常驻单元 |
|--:|--:|--:|--:|--:|
| 0.125 | 0.85% | 15.49% | 102 | 176 |
| 0.250 | 57.00% | 57.11% | 210 | 353 |
| 0.500 | 72.14% | 77.72% | 420 | 707 |
| 1.000 | 79.20% | 92.89% | 841 | 1414 |
| 2.000 | 98.42% | 98.99% | 1686 | 2828 |
| 4.000 | 99.73% | 99.73% | 2994 | 2994 |

读法：同"常驻字节占比"下两条量化线几乎重合（0.25 GiB：57.00% vs 57.11%，驱逐 471,750 vs 471,607）——
命中率由"预算里能装多少条访问序列"决定，位宽本身不改变路由；同字节预算下 q2_k 更高（1 GiB 多装 68% 单元）；
4 GiB 两者都 99.73%、0 驱逐。**0.125 GiB 那一行的 0.85% 是 LRU 抖动**（驱逐 1,091,214 次），不是解析错误。

口径：这是 **LRU + 字节预算的 cache 模拟**，不是端到端延迟，也不是"无损"。原始输出
`e3/trace/olmoe-q4km.sim-ab.md`（measured 版）、整理稿 `e3/artifacts/moe-trace.md` §6，复现命令见该文 §7。

## E3-min 实测（2026-11-30）——两条真路由 trace

补丁只观测（三处一行插入 + 一个头文件，`MOE_TRACE=<file>`）；未设置时不改路由/内核/调度/同步。
**设置了会让调度器在每个登记节点提前结束 split 并同步，所以带 trace 的 build 的吞吐在本项目里一律不引用。**

| trace | trace_source | 规模 | 严格校验 | 可复现 | 与 checkpoint 对齐 |
|:--|:--|:--|:--:|:--|:--|
| olMoE-1B-7B q4_k_m | `measured:olmoe-1b-7b-q4km.clean.jsonl` | **45,855 条 / 16 层**（层 0–14 各 2977 pos，层 15 1200 pos） | PASS | 同参数三次**逐字节一致**（记录值：trace sha256 `6a8f1be7…`；产物 gz sha256 `f1c0b0d1…`、解压 11,678,299 B） | `layers_traced=16`、未知层 `[]`、越界 id 0 → **3,072** 单元 |
| qwen4exp（UD-IQ4_XS） | `measured:qwen4exp-udiq4xs.jsonl` | **21,277 条 / 48 层**（层 0–46 各 452 pos，层 47 为 33） | PASS | 只采一次（**未做**逐字节复现） | `layers_traced=48`、未知层 `[]`、越界 id 0 → **73,728** 单元 |

口径：olMoE 在 395-B（`-ngl 99 -c 8192 -b 2048 -t 16 --no-warmup -st --seed 13`，prompt 1778 token + 生成 1200，
`build-k1/bin/llama-cli` + 本补丁）；qwen4exp 在 395-A（`-ngl 99 -c 512 -b 128 -ub 128 -n 32 --no-warmup -st --seed 13`，
`--load-mode mmap`）。两条都是 `MOE_TRACE` 补丁 + 调度器 eval callback 读回（不是算完图再按指针读——
那样实测有 27,836/45,886 行负权重）。原始产物：`e3/trace/olmoe-1b-7b-q4km.clean.jsonl.gz`（解压 11,678,299 B）、
`e3/trace/qwen4exp-udiq4xs.jsonl.gz`（解压 6,617,219 B / 21,277 行）、画像 `e3/trace/olmoe-q4km.profile.md`；
整理稿 `e3/artifacts/moe-trace.md` §4/§5/§9。**证据缺失项**：qwen4exp 的一次性采集没有第二份独立复现件，
所以那一行只有"严格校验 + 与 checkpoint 对齐"两条，没有"逐字节一致"。

**路由画像的负结果（它改变了 E2 的卖点）**：两个模型都近均匀——olMoE top1 占 3.4–5.8%、90% 覆盖要 **54/64**；
qwen4exp top1 占 0.4–0.9%、90% 覆盖要 **439–444/512**（均匀分别是 1.56% 与 0.20%，实测约均匀的 2–4.5 倍）。
"少数热专家、小缓存高命中"在这些件上不成立 ⇒ 专家缓存的价值只能记在字节账目与淘汰策略上。
逐层画像表在 `e3/artifacts/moe-trace.md` §5/§9，本文件不复制 64 行表格。

## 量化线加载器矩阵（G10）实测

判据是逐片 `--gate-only`（E0 的逐张量字节账目）**加** ADR-0017 C2 的完整性算术：`sum(各片张量数) == split.tensors.count`。
两者缺一只能算"部分就位"。

| 量化线 | 机器 | 片数 | 逐片闸门 | 完整性算术 | 结论 |
|:--|:--|--:|:--:|:--|:--|
| UD-IQ4_XS（`qwen4exp`） | 395-A | 4 | **4/4 PASS** | 0+1186+37+1 = **1224** == 声明 1224 | 就位 |
| UD-IQ3_XXS | 395-B | 4 | **4/4 PASS** | 0+1210+13+1 = **1224** == 声明 1224 | 就位 |
| GSQ-RCO IQ2_XS（`deepseek41`） | 395-B | **6/6 在盘** | **6/6 PASS** | 0+282+265+254+241+1 = **1043** == 声明 1043 | 就位（单机装不下：247.57 GiB > 124 GiB） |

三条口径：① 第 1 片是**纯元数据片**（0 张量），"只扫第一片"在分片模型上必然得到空结论，所以必须逐片；
② GSQ-RCO 的三份清单（`SHA256SUMS`/`sizes.expected`/`verify.log`）**各有 7 项**，第 6 片以 engram 表的形式列在其中；
它被漏掉的唯一原因是**文件名不带 `-00006-of-00006` 后缀**，按分片模式发现时会跳过——这是命名不匹配，不是缺件（勘误见 ADR-0017）；③ 两台机上跑的是推送的同一份 engine（`push.py` sha256 校验），所以两侧结论可直接比较。
证据：`e3/artifacts/quant-matrix.md` §1/§3.1、`e3/state/r2-g10-gate-{A,B}.txt`、`r3-g10-split.txt`、`r14-g10-udiq3-B.txt`。

## 量化线运行时复证（G11/G12）实测

| 项 | 形态 | 结果 |
|:--|:--|:--|
| G11 UD-IQ4_XS 运行时 | 395-A 上从零配置 + 构建 `llama-cli`（HIP `gfx1151`），加载 4 片 | 权重 **93,672,359,738 B**（87.24 GiB）；短跑两轮生成文本**逐字节相同**（sha256 `5f2c61ee…`）；prompt 97.1/98.7 t/s、gen 25.1/25.2 t/s——**单次短跑口径，不作稳态结论**，无 golden logits 对照 |
| G12 GSQ-RCO 负向对照 | 只给第 1 片路径启动 | **rc=1，0.17 s** 内在 `-00006-of-00006.gguf` 上拒绝，内存零增长 ⇒ ADR-0017 C2 的可执行形态 |
| G12 GSQ-RCO 运行时 | 5 片 144.57 GiB + Engram 103.00 GiB = **247.57 GiB** 对 124 GiB UMA | **算术上不成立**：判据已改为"双机形态 `-n 64`"（用户决定），缺的第 6 片是发布侧问题 |

口径：G11 只证明"能加载、能解码、同参数可复现"，**不证明数值正确**（`-n 16`、512 上下文、`--no-warmup`、只两轮，
那两个 t/s 数字不得用于任何吞吐对比）；加载期 `used` 峰值约 72 GB、跑完回落 12 GB。
证据：`e3/artifacts/udiq-runtime.md` §2/§3、`e3/artifacts/gsqrco-runtime.md` §2/§4、`e3/state/r4-g12-negctl.txt`。

## 已知缺口（诚实记录）

1. **GSQ-RCO 配方的完整件仍然没有**（两台机全盘检索只有 5 片，缺 `split.no=5`）。现象层面（同一 checkpoint 内
   专家字节不均）已在 olMoE 的 K 系混量上实测（spread 1.31–1.46）。片源到位后只需重跑闸门与扫描，代码不用改。
2. **E1b 的"输出逐 token 不变"仍未验**：真 trace 已经能把 A/B 换成 measured，但"换放置不改输出"要靠前向路径，
   本仓库自己不做前向；现在的证据只到专家 slab 的字节级（3072 单元 sha256 全等）。
3. **qwen4exp 那条 trace 没做复现件**，也**没有**该模型的量化 A/B（那台机只有一条量化线）。
4. olMoE 真件放在内网机 `~/models/gguf/olmoe-e1/`（约 6.8 GB，Apache-2.0）；权重不进 git，复现命令在上面
   「真件资产」一节——这一节就是替代旧文档里"资产在内网某路径"这类失效指针的东西。

## 下一步

E1/E2/E3-min 的引擎侧已经量完。接下来按 ROADMAP 不是"再多跑一次 A/B"，而是两条互斥的路：
**容量线**（双机分片把 53.692% 当起点推进，代价已知在加速器的形状上）或**速度线**（已按判据停表，
重开需要新判据或更多机器）。trace 侧的下一个真实增量是 qwen4exp 的复现件与它的量化 A/B——那要另一台有第二条
量化线的机器，不需要改代码。
