# engine/ — 已落地的部分（E0 · E1 · E2 · E3-min · S1 服务层）

trace 侧的下一个真实增量仍是 qwen4exp 的复现件与它的量化 A/B——那要另一台有第二条量化线的机器，不需要改代码。
python3 -m engine.cli.serve --config serve.json        # S1：两台 llama-server 后面的一层（见下）
# engine/ — 已落地的部分（E0 · E1 · E2 · E3-min · S1 服务层）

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
engine/core/placement/kv.py   KV 账：按层（全注意力层数、indexer、固定循环状态）算 B/token，再按上下文换算
engine/backend/trace.py       trace 协议 v0（JSONL）：严格校验、逐层画像、build_hotness（E3-min）
engine/backend/adapter.py     runner 契约（命令拼装；不声称执行过）
engine/cli/scan_gguf.py       命令行：跑闸门、出计划、写 json/md
engine/cli/run_sim.py         命令行：同一模型不同量化的 A/B 预算扫描（`--trace` 合成 / `--trace-jsonl` 实测）
engine/cli/trace_stats.py     命令行：`trace × model → hot.json + profile.md`（`trace_source` 从这里进下游）
engine/cli/kv_budget.py       命令行：上下文扫描下的 KV 字节与「装不装得下」
engine/serve/upstream.py      一个 llama-server 后端：/health、/completion、/slots 的 save/restore
engine/serve/kvstore.py       文档级 KV 文件索引：键含模型/构建/ctx/KV 类型版本戳，按字节预算淘汰
engine/serve/router.py         多槽路由：会话粘性 + 槽内前缀亲和 + 短请求优先；每槽一个在飞请求
engine/cli/serve.py           命令行：读 serve.json 起 HTTP 服务，POST /completion 透传（S1）
engine/serve/planner.py       配置表与拒绝规则：槽数×上下文（单请求 1×64K/128K/256K；并发 2×256K、4×64K/128K/256K；1×512K）+ 批/FA/装载
engine/cli/plan_run.py        命令行：给定 ctx 输出槽规划 + 行军 flag；`--allow-output-change` 才给会改 id 的选项，`--slots N` 才要并发
engine/tests/                 合成 GGUF + 真件断言（16 E0 + 11 E1 + 14 E3 侧 + 15 KV 侧 + 12 S1 服务层；4 项需真件 env，项数以 `make engine-test` 输出为准）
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
python3 -m engine.cli.kv_budget --gguf 模型.gguf --ctx 8192,32768,131072,262144 --vram 8 --md kv.md`r`npython3 -m engine.cli.serve --config serve.json        # S1：两台 llama-server 后面的一层（见下）
#   --gguf 读 GGUF 元数据；机器上没文件时用 --meta meta.json（GGUF 键值对象）
#   --indexer-bytes / --fixed-mib 传实测值（loader 的账），不传会按 head_count×key_length 推并注明
# 真件测试/扫描要两个 olMoE 量化件：ENGINE_GGUF_MOE=q4_k_m ENGINE_GGUF_MOE_ALT=q2_k
#   权重不进 git。资产在哪、怎么复现见下面「真件资产」一节。
```

退出码：0 闸门通过；1 记账/结构不精确；2 读不了（不是 GGUF、版本不支持、或含非标准张量类型）。

## 真件资产（不进 git）

两个 olMoE 量化件按 `allenai/OLMoE-1B-7B-0924-GGUF`（Apache-2.0）取，放在 `$MODELS/olmoe-e1/`（`MODELS` 默认 `$HOME/models/gguf`）：

```bash
MODELS=${MODELS:-$HOME/models/gguf}
mkdir -p "$MODELS/olmoe-e1" && cd "$MODELS/olmoe-e1"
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
**字节不变不等于输出不变**：下一节把同一条专家组搬到 host tier 再比采样 id，结论是 token 序列会变。

口径与证据（对账后改写）：这张表是**合成 trace**（`trace_source=synthetic:*`），只证明机制与字节账目。
它此前指向 `e3/trace/olmoe-q4km.sim-ab.md` 的"合成版"，但那个文件现在是 **measured 版**（就是上面 E2 节那张表），
合成版的报告在 `e3/` 下已不存在。逐行对账后：`zipf 0.25`、`hotset 0.25`、`uniform 2 GiB` 三行和
"2 GiB×zipf 封顶 79.87%"能在 `e3/state/r21-blob-changelog.md` 的 v0.4.0 段落（命中率在第 340 行、3072 单元
在第 334 行）找到；**`zipf 0.5 GiB` 与 `zipf 1 GiB` 两行、"字节口径 62.84% → 67.75%"这句，`e3/` 下没有任何
文件产出它们 ⇒ 证据缺失**，按规矩标出来，不删也不补数字。全量测试的原始输出仍是
`e3/state/r4-engine-test-B2.txt`。

## E1b output-identity（measured，2026-12-06）——换 tier 会改采样 token 序列

E1a 证的是字节不变；这一节证的是它**不能**推出 token 不变。同一请求（`llama-server` `/completion` +
`return_tokens`，ctx 4,096、`n_predict 256`、`temp 0`、`top_k 1`、`seed 13`、同一份 3,625 token 的确定性填充
prompt），只换专家放置：

| 臂 | 参数 | ROCm0 / ROCm_Host 模型 buffer | GTT 峰值 | host RSS 峰值 | 图 splits（pp/tg） | CPU 峰值 | gen t/s | 与 A0 逐 id |
|:--|:--|:--|--:|--:|:--|--:|--:|:--|
| A0 | `-ncmoe 0` | 3961.35 / 55.27 MiB | 5,375,946,752 | 582,716 KB | 2 / 2 | 110% | 43.2 | 基线 |
| A8 | `-ncmoe 8` | 2101.35 / 1915.27 MiB | 3,446,566,912 | 2,489,428 KB | 26 / 18 | 1090% | 39.2 | **否，首异 75（175/256）** |
| A16 | `-ncmoe 16` | 241.35 / 3775.27 MiB | 1,496,215,552 | 4,394,452 KB | 49 / 34 | – | 37.2 | **否，首异 44（197/256）** |
| B8 | `-ot …=ROCm_Host`（同 8 层） | 2101.35 / 1915.27 MiB | 3,446,566,912 | 2,489,600 KB | 26 / 18 | – | 39.3 | 否，**与 A8 逐 id 相同** |

读法：① 每臂两腿逐 id 相同（可复现），`n_ids` 全部 256；② 臂不是空操作——每 2 层 GTT −460 MB / host RSS
+480 MB，与 P3 的旋钮系数一致；③ 64 token 的探针腿 A0 与 A8 仍逐 id 相同，分歧是累积到第 64–75 个采样之间
才翻掉一个贪心选择；④ **B8 在 buffer 账、splits、ids、速率四项上与 A8 全同**：`-ncmoe` override 到 CPU buffer
后 loader 落到设备自己的 host buffer，直接 `-ot …=ROCm_Host` 落到同一个 buffer，于是同一张图、同一个 CPU 侧
实现（CPU 峰值 110% → 1090%）。这个 build 没有「权重在 host、计算在设备」的可达配置，所以差异只能记在
「离开设备 buffer」这一层，不能单独归因到放置。

口径：单模型（olMoE q4_k_m）、单构建、单机（124 GiB UMA）、单 prompt、256 个贪心 token；只比 sampler 的 id
序列，不比 logits；B8 用 `--load-mode none`（mmap 打开时 loader 会把 host buffer 类型静默改回 CPU buffer）。
判据与决策表在 [ADR-0020](../docs/decisions/0020-e1b-output-identity.md) 的 §预注册，证据 `e3/p-line/e1b/`。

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
（2026-12-04 更正：这 0.85% 的来源是下面口径修正里说的回读缺陷，不是 LRU 随机抖动；本句保留原文，更正写在这里。）

口径：这是 **LRU + 字节预算的 cache 模拟**，不是端到端延迟，也不是"无损"。原始输出
`e3/trace/olmoe-q4km.sim-ab.md`（measured 版）、整理稿 `e3/artifacts/moe-trace.md` §6，复现命令见该文 §7。

> **口径修正（2026-12-04）：被回放的决策序列里有 58.2% 的行不是路由器的输出。** 45,855 条里 26,671 条
> （`token_pos` 0..1777 的 prefill 段）来自一次**有缺陷的回读**：`ggml_argsort_top_k()` 返回的是完整 argsort 的
> **视图**（`ne[0] = k`，`nb[1]` 仍是 `n_expert × 4`），采集侧却按连续字节拷贝，于是 `n_tokens > 1` 时
> 每 8 行恰好是"某个 token 的整条 64 长 argsort"——块内不重复、全层槽位计数 222/223。形状校验和
> "三次逐字节一致"都放过了它；成因与缺口写在 [ADR-0015](../docs/decisions/0015-e3min-backend-trace.md) 的
> 2026-12-04 追加节。按"按行、按张量自己的 stride"修好后在同一台机器复采一次（同 prompt、同 `-b 2048`）：
> prefill 段块分区率 **0/3458**，生成段 **1008/1008 行与旧件逐位相同**（改动只落在多 token ubatch 的回读上）。
> 有效复采上，prefill 段最热专家占 **12.4%** 的槽位、`distinct 比 0.339` ⇒ **这一节支持过的"两个模型都近均匀
> 路由"没有被复现**，那个负结果是由那 58.2% 的缺陷行拉出来的。换成英文散文 prompt 再采一条（同机、同参数）：
> prefill 段 top-1 占 **7.6%–12.1%**、覆盖 90% 访问要 **33–50/64** 个专家（旧件说 3.4%–5.8% 与 54/64），
> 即"近均匀"不成立，而"没有小热集"这条在散文上仍成立（33–50 个专家才够 90%，小缓存抓不住）。
> **命中率表已在有效 trace 上重算**（同口径、同 `run_sim`）：q4_k_m 在 0.125 GiB 的字节命中率
> 散文 **80.24%**、数字词 **95.34%**（旧表 **0.85%**，那一行是缺陷行造成的抖动），0.25 GiB 分别是
> 95.13% / 95.49%。回放顺序是 trace 文件的「ubatch → 层 → token」，与 prefill 的真实执行顺序一致
> （一层一层过），所以这不是回放顺序带来的假高。完整的六预算表在 `e3` 证据里；
> **E2 的结论（"没有小热集、缓存只值字节账目"）需要在这一点上重写**，那属于 P2 收口那一节，不在本 PR。
> 命中率表本身是 LRU 字节账目，未被证伪；
> 引用时要说明被回放的序列里有近六成行不可用。形状之外再加一道语义闸门：`engine.cli.trace_check`
> （`engine.backend.trace.routing_sanity`）。
>
> **重写后的结论（2026-12-04，管理员签字后入库）**：命中率表的正确数字是 q4_k_m 0.125 GiB 散文 **80.24%**、
> 数字词 **95.34%**，0.25 GiB 95.13% / 95.49%，4 GiB 两者都 99.58% / 99.70%。所以"专家缓存只值字节账目、
> 抓不到热集"这句作废——**小预算就能抓住大部分访问**（每个层约 34/64 个专家就够 80%）。
> "没有小热集"只在"90% 覆盖要 33–50/64"这个意义上仍然成立；旧表的 0.125 GiB 一行（0.85%）与它上面的
> 六预算表都是缺陷序列的产物，保留只为记录。

## KV 账（measured，2026-12-03）——按层算，不是按模型算

`engine/core/placement/kv.py` 把 KV 记成「层 × token」，不是「模型 × token」。混合注意力模型里只有一部分层保留
K/V，其余层留大小固定的循环状态；另有 indexer 的 K-only 缓存。同一份 GGUF 元数据，两种算法差 3.2 倍：

| 口径 | B/token | KiB/token | 说明 |
|:--|--:|--:|:--|
| 标量公式（每层都当全注意力、且不含 indexer） | 98,304 | 96.00 | 高估 3.2× |
| 按层（12/48 层全注意力 K+V + indexer 512 B/层/token） | 30,720 | 30.00 | 与 loader 自报账同值 |
| 实测（`-c 16384` 与 `-c 32768` 的 GTT used 峰值差 ÷ 16,384） | **30,976** | **30.25** | 与按层预测差 0.83%（判据 ≤3%） |

模型：48 层、`full_attention_interval=4`（层号 3,7,…,47 共 12 层全注意力）、`head_count_kv=2`、
`key/value_length=256`、K/V 为 f16；indexer 缓存 K-only，实测 512 B/层/token（`head_count×key_length` 推出来是
1,024 B，对不上，元素布局未定——按实测值喂，别按推导值）。

单机 262,144 上下文（同一台 124 GiB UMA 机器，权重 93,672,359,738 B）：

| 项 | 实测 |
|:--|:--|
| 声明上下文 = 可达上限 | **262,144**，9 个测点全 `rc=0`、无 OOM；GTT 峰值 73,736,691,712 B（采样口径：去掉退出前 15 个样本的 `peak_noexit`），余 51.3 GiB |
| KV 总量 @262,144 | 8,053,063,680 B（**7.50 GiB**）；按实测斜率 7.56 GiB。若按标量公式会误算成 24.0 GiB |
| 生成 p50 | 24.269 / 22.539 / 20.574 / 16.952 t/s @ 8k/32k/64k/128k |
| prefill 自报 | 563.1 / 498.1 / 416.7 / 309.3 t/s @ 同上 |
| 复现 | 同 prompt 两次生成段 284 B 逐字节相同 |
| 检索 · 易档（8 探针 × 深度 0.10/0.50/0.90） | 24/24 |
| 检索 · 加难五档（单针 / 近失配 / **两跳** / 计数 / 位置） | **4 PASS / 1 FAIL**：两跳答 `NONE`（判记录不存在），单针、近失配、计数、位置四档精确命中 |
| KV 落 host（`-nkvo`） | 省 7.50 GiB GTT；生成 13.093 → **2.255 t/s（5.8× 慢）**，prefill 只慢 7.7%，输出不变 |

口径：所有长上下文点填到 `0.90·c`（262,144 处 = 235,937 token），语料是确定性合成填充（`synthetic:filler`）；
`prompt t/s` 是 CLI 自报**均值**、`gen` 是 62 个解码间隔的中位数取倒数，两种口径分列、不相加；每点 3 腿，
3+3 的置换检验地板是 `p=0.10`，**只报中位与区间，不声称显著**。检索分两档测：易档（8 条同格式干扰 + ID→码精确匹配）
24/24，说明这一档难度没打穿；加难后单针、近失配、计数（7 条 `ZX7` 的单元行号逐个报对）、位置（三条倒序）四档过，
**两跳（记录 A 只说"值在记录 B"）失手，答 `NONE`**——所以 **262k 检索不是无损，破点在间接引用而不是距离**。
两跳那一档每次只跑一次、语料是合成的，因此否证"无损"是够的，给不出失败率。原始日志与逐闸门文件在内网笔记树，本仓库不含。

### KV 量化（P1，measured，2026-12-03）

`-ctk/-ctv` 把 K/V 缓存按块量化。量化 V **必须**开 flash attention：不带 `-fa` 时 llama.cpp 在初始化阶段拒绝，
`llama_init_from_model: quantized V cache requires flash_attn to be enabled`，`rc=1`。所以三个臂（含 f16 对照）
全部 `-fa on`，比值里不掺 FA 这一个变量。

**记账与 loader 逐字节对上。** 8,192 cells、12 层的两份缓存：f16 `192.00 + 48.00 MiB`、q8_0 `102.00 + 25.50 MiB`、
q4_0 `54.00 + 27.00 MiB`；`kv.py` 从同一份元数据算出 **251,658,240 / 133,693,440 / 70,778,880 B**。
indexer 那条 K-only 缓存跟着 **K** 的类型走（512 / 272 / 144 B 每层每 token）。

| 臂 | B/token（loader 分配） | 262k KV 总量 | 对 f16 | GTT 峰值 @262k | gen p50 @262k | 比值 |
|:--|--:|--:|--:|--:|--:|--:|
| f16 / f16 | 30,720 | 8,053,063,680 | — | 73,730,871,296 | 12.740 | 1.000 |
| q8_0 / q8_0 | 16,320 | 4,278,190,080 | −3,202,654,208 | 70,528,217,088 | 8.496 | **0.667** |
| q4_0 / q4_0 | 8,640 | 2,264,924,160 | −5,215,903,744 | 68,514,967,552 | 11.903 | **0.934** |

gen p50（t/s，3 腿中位）随上下文：

| 上下文 | f16 | q8_0 | q4_0 |
|--:|--:|--:|--:|
| 8,192 | 24.020 | 23.850 (0.993) | 23.902 (0.995) |
| 32,768 | 22.273 | 21.539 (0.967) | 22.166 (0.995) |
| 131,072 | 16.890 | 14.130 (0.837) | 16.742 (0.991) |
| 262,144 | 12.740 | 8.496 (0.667) | 11.903 (0.934) |

**读法**：中短上下文没有收益；上下文越长 q8_0 越慢（262k 掉 33%），q4_0 在 128k 持平、262k 掉 6.6%。
KV 字节确实降了（GTT 峰值同步下降），但换不到时间——解量化代价按 KV 元素数走，省下的字节按位宽走。
KV 斜率（16,384→32,768 的峰值差 ÷ 16,384）是 f16 30,976 / q8_0 18,048 / q4_0 10,368 B/token 对分配账的
30,720 / 16,320 / 8,640：f16 多 0.8%，两条量化臂各多 1,728 B/token（与位宽不成比例、**未定位**）。
斜率本身还随上下文段抬升（f16 在 128k→262k 段 32,681 B/token），所以它只说明量级，不是精确分配账。

**逐 token id 不一致。** 用 `llama-server` 的 `/completion` 取 sampler 原始 id（`return_tokens`，262k、同一 prompt、
`n_predict 256 / temp 0 / top_k 1 / seed 13`）：q8_0 从第 **43** 个 token 起与 f16 分歧（**147/256** 个位置不同），
q4_0 的第一个采样就是 **EOS**（`n_ids=1`、生成 0 B）。CLI 口径下三臂都生成 256 token，但生成段与 f16 在四个上下文
都不相同（首个不同字节最早落在第 85 字节）。所以"量化 KV 无损"不成立，这一条与速度、内存各自独立。

口径：3 腿中位、`p=0.10` 地板，只报中位与区间；同一臂的 3 腿生成段逐字节相同（三臂四上下文全部成立）；
`prompt t/s` 是 CLI 自报均值，与 gen p50 分列。

**质量侧只测了 q4_0**（唯一过内存判据的臂）：262k 的 H1–H5 五档全部 PASS，其中 H1/H2/H5 的生成段与 L6 的 f16
**逐字节相同**，H4 答案对但引用的行号整体 +1，H3（两跳）从 f16 的 FAIL/NONE 变成 PASS——补跑的 f16 + `-fa on`
对照腿仍是 FAIL 且生成段与 L6 的 `-fa off` 逐字节相同，所以翻转归因到 KV 量化而不是 FA；仍是单次观测，
不写成"量化改善了检索"。q8_0 没跑质量。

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

> **2026-12-04 更正**：这一段依据的是上面那份 trace，它的 prefill 段 58.2% 的行不是路由输出（成因见
> ADR-0015 的 2026-12-04 追加节）。有效复采上的画像是 top-1 **7.6%–12.1%**、90% 覆盖 **33–50/64**
> （散文）与 **12.1%–12.5%**、**10–20/64**（数字词），所以"近均匀"不成立；命中率表同理已在有效 trace 上
> 重算（见 E2 节末的口径修正）。"没有小热集"这条在散文 prompt 上仍成立，但"缓存只值字节账目"要重写，
> 那属于 P2 收口的评审。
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
它被漏掉的唯一原因是**文件名不带 `-00006-of-00006` 后缀**，按分片模式发现时会跳过——这是命名不匹配，不是缺件（勘误见
[ADR-0017](../docs/decisions/0017-udiq-gsqrco-contract.md)）；③ 两台机上跑的是推送的同一份 engine（`push.py` sha256 校验），
所以两侧结论可直接比较。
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
2. **E1b 的 output-identity 已验，是负结果（2026-12-06）**：把专家权重从设备 buffer 移到 host buffer，
   采样 token 序列会变——`-ncmoe 8` 首异第 **75** 个 token（175/256 不同）、`-ncmoe 16` 首异第 **44** 个
   （197/256），同臂两腿逐 id 相同。而且这个 build 里没有「权重在 host、计算仍在设备」的配置：直接
   `-ot …=ROCm_Host` 与 `-ncmoe 8` 在 buffer 账、graph splits、ids、速率四项全同 ⇒ 落点与计算路径不可分。
   所以 E1a 的「3072 个专家单元 sha256 全等」**不能**升级成「输出逐 token 不变」。判据、逐腿表与不声称见
   [ADR-0020](../docs/decisions/0020-e1b-output-identity.md)，证据在 `e3/p-line/e1b/`。
3. **qwen4exp 那条 trace 没做复现件**，也**没有**该模型的量化 A/B（那台机只有一条量化线）。
4. olMoE 真件放在 `$MODELS/olmoe-e1/`（约 6.8 GB，Apache-2.0）；权重不进 git，复现命令在上面
   「真件资产」一节——这一节就是替代旧文档里"资产在内网某路径"这类失效指针的东西。
5. **KV 侧已补量化，但仍有洞**：`-ctk/-ctv` 的 q8_0/q4_0 已测（见上），K-only 量化、`-c > 262,144` 的外推域、
   100% 填充、真实语料上的长上下文质量都没测。量化臂的质量只测了 q4_0 的 H1–H5（五档各一次，全 PASS），q8_0 没测。
   indexer 缓存的元素布局仍未定：实测每层每 token **256 个元素**（f16 512 B、q8_0 272 B、q4_0 144 B），
   而 `head_count × key_length` 是 512 个元素，差一半。KV 斜率里那条与位宽无关的 1,728 B/token 分配**未定位**。
   检索的加难五档每档只跑一次，两跳失手是单次观测，给不出失败率；语料是合成的，真实语料不能外推。

## S1 服务层实测（2026-12-07）

两台各一个 `llama-server -np 1`，前面是 `engine/cli/serve.py`。两个数：

| 目标 | 实测 |
|:--|:--|
| 双副本聚合吞吐 | 8 请求 × 256 token 并发：**140.066 vs 70.195 t/s = 1.995×**（两台各 1024 token） |
| 同文档重问不重算 | `prompt_n` **3,635 → 8**、`prompt_ms` **1,250.5 → 27.1**（1/46），缓存路径与冷重算 **id 16/16 相同** |
| 单请求不回归 | 负载 p50 **9.14 s** 对单机 **16.41 s**；单条服务本身 **0.374 s** |

口径：olMoE q4_k_m（两台都有），ctx 4,096（模型 `n_ctx_train` 的上限）。**长上下文双副本没有测**——IQ4_XS 只在 host-a。
缓存键 = 模型 sha + 构建 + ctx + KV 类型 + 文档 id；任一变化即失效。细节与不声称见 [ADR-0022](../docs/decisions/0022-serving-router-kvdisk.md)，
证据 `e3/s-line/s1/`。

**部署配置现在可以由计划驱动**（[ADR-0028](../docs/decisions/0028-plan-driven-deployment.md)）：`serve.json` 的上游块
可以写 `"plan": {"slots": 4, "ctx_per_slot": 262144, "fa": "on"}`，启动时拿后端自己的 `/props` 对一遍
`total_slots` 与每槽 `n_ctx`，不一致就**拒绝启动**并指名道姓；后端只是不可达则警告后继续（router 要能绕开掉线的机器）。
`fa` 不可观测，只记录不核对。`plan_run --json` 现在带 `fa`，它的 `{slots, ctx_per_slot, fa}` 可以直接粘进 `serve.json`。

### 两箱长上下文部署（2026-12-08 实测过的形状）

两台各起一个 256K 的槽（`-np 1 --kv-unified-per-slot 262144 -fa on`，即 `plan_run --ctx 262144` 给的档位），
前面一个 router。**先起后端、再起 router**：带 `plan` 时 router 会在启动时核对 `/props`，后端没起就只是警告，
但形状对不对要等它起了才知道。冷启动每台约 2.5–3 分钟。

| 判据 | 实测 |
|:--|:--|
| 双副本聚合（8 条 31,933 token 并发） | 单机 **523.88 s** → 双机 **260.51 s = 2.011×**，两台各 4 条 |
| 每请求 p50 | **163.76 s** 对单机 **293.29 s** |
| 单条 235,885 token × 2 台 | **1147.1 / 1137.9 s**（请求墙钟，不含装载），GTT 均 73.73 GB |
| 文档级缓存（256K） | 槽文件 **7.61 GB**、save **2.62 s**、重问 **2.4 s**（`prompt_n` 235,886 → 4） |

缓存只在**本机**节点上配（`local: true`）：远端节点删不了文件，超预算时 router 会**拒绝保存**
（`engine_cache.save_refused`）而不是让盘一直长。细节见 [ADR-0022](../docs/decisions/0022-serving-router-kvdisk.md)
的 2026-12-08 追加节，证据 `e3/dual2/`、`e3/kvcache256/`。

### 每箱几槽：两条路买的是不同的东西

| 目标 | 形状 | 依据 |
|:--|:--|:--|
| 每条请求满速、双机叠加吞吐 | **每箱 1 槽 × 256K** | 本轮 8 条 31,933 token 并发：单机 523.88 s → 双机 **260.51 s = 2.011×**，p50 163.76 s 对 293.29 s |
| 同时挂更多请求（容量） | **每箱 4 槽 × 256K，必须 `-fa on`** | ADR-0027 C2 四条并发全完成、GTT 98.96 GB；R4 经 router 四条判据全过（同一 GTT） |

**多槽不买吞吐**：`np=2` 每流 decode 是单槽的 0.77×、合计 1.064×；`np=4` 合计 1.26×（ADR-0024）。
所以「要更快」是加机器（每台有自己的总线，零通信），「要更多并发」才是加槽——而 4 × 256K 没有 FA
起不来（f16 + `-fa off` 死在 13.8 GiB 的 pp compute buffer）。

两箱 1 槽 + 4 槽并存是可以的（一台满速副本、一台容量副本），但 `serve.json` 的上游块各自带
`plan`，router 会分别核对——不要让两台跑不同形状却写同一份 plan。

### 流式转发与过载（2026-12-09）

`"stream": true` 的请求按 SSE **原样透传**（[ADR-0029](../docs/decisions/0029-streaming-and-runtime-boundary.md)）。
这一层之前只会把响应整段读完再返回一个 JSON：235K 要空等 19.2 分钟，而桌面 webview 在 60 秒静默后
就把请求判死了——后端给出答案时客户端早就不在了。

| 项 | 实测 |
|:--|:--|
| 235K 的 TTFT | **1148.5 s**，等于后端自己的 `prompt_ms`（比值 **1.0001**） |
| 预填期间最长静默 | **5.0 s**（`stream.beat_s`，默认 5） |
| 2 / 4 / 8 条并发流经 router | 对直连 **0.9954 / 1.0002 / 1.0093**，每档 N/N 完成 |
| 中途断开到槽回 0 | **8.2 s** |

三件要知道的：

- **后端自己每 30 s 也发一个裸 `:` 注释**（预填期间也不例外，`e3/stream/probe_ping.py`）。
  router 的 5 s 心跳是把 60 s 那条客户端线**收紧**，不是补一个后端缺失的功能。
- **取消不是瞬间的。** 关闭下游连接不会停住后端——预填期间它碰不到 socket。router 要 `shutdown(2)`
  上游 socket 才有效（实测 3.3 s 停），而静默期只有心跳会撞上死连接，所以取消延迟 ≤ `2 × beat_s + 3.3 s`。
- **`limits` 决定进不来的请求看到什么**：`queue_max`（默认 32）与 `queue_timeout_s`（默认 30 s），
  超了就是 `503` + `Retry-After`。准入发生在写任何响应字节之前，所以流式请求不会「200 之后被掐断」。

证据 `e3/stream/`（冒烟与两根探测）、`e3/stream2/`（预注册 + 三条腿 + 一次失败记录）。

### 真负载：长度参差 + 饱和并发（2026-12-10）

上面所有数字都是"形状通过"：等长 8 条、单条 235K、4 槽容量。补一批**参差长度**：24 条分三档
（14 条 2–8K、8 条 16–32K、2 条 128K 与 235K），合计 621K token，一次性全发，全部流式。

| 判据 | 实测 |
|:--|:--|
| 双机 vs 单机墙钟（各在冷缓存下跑一次） | **1388.4 s** 对 **2042.0 s** = **1.471×** |
| 预填速率（与箱数无关） | 短 618 / 612、中 531 / 530、长 230 / 233 t/s |
| 单条 235K 的自身预填 | **1157.1 / 1133.7 s**（两臂差 2.3%，在噪声内） |
| 单条 235K 的排队 | **230.1 s** 对 **907.1 s** |
| 过载（40 条、默认 limits） | **30 次 503 全部是等待超时**；`queue_max` 从未触顶；结束后 `busy` 归零 |

三点：

- **第二台买的是排队，不是算力。** 同一条 235K 请求的预填在两臂里都是 1134 秒上下——它不可拆。墙钟下限由
  最长的那一条决定，不由总 token 决定。混合负载里有超长请求时，加机器的收益上限就是"让它早点开始"。
- **`queue_timeout_s` 默认 30 s 会把长请求饿死。** 40 条一起发时，235K 那条排在两条短请求后面，30 秒内
  轮不到槽，直接 503。而队列满（`rejected_full`）在这种负载下一次都没触发——超时先把队列排干了。
- **短优先的边界是字符，不是 token。** `short_chars` 默认 32,000 字符，约 **6.5K token**；此前写的
  "~8K token"偏大一档（8K token 约 38.7K 字符，实际走长档）。真短请求（≤4K token）的 TTFT p95：
  双机 **29.6 s**、单机 **68.8 s**。

证据 `e3/loadmix/`（预注册 + 四条腿 + 一次作废重跑）。


## S2 配置扫描实测（2026-12-07）

同一模型（IQ4_XS）只改旋钮，在 7,300 与 117,914 token 上各扫一遍（ADR-0023，证据 `e3/s-line/s2/`）：

| 臂 | 8k | 128k |
|:--|--:|--:|
| `-b 2048 -ub 512 -fa off -lm mmap`（默认） | 585.2 | 220.3 |
| `-b 512` | 577.1（−1.4%） | 223.5（+1.5%） |
| `-ub 2048` | 569.0（−2.8%） | **ROCm OOM** |
| `-lm none` | 571.6（−2.3%） | **ROCm OOM** |
| `-fa on` | 611.8（+4.5%） | **316.4（+43.6%）** |

`-fa on` 在 128k 上 CLI 复核是 **1.579×**（198.2 → 313.0 t/s），但生成 id 从第 9 个 token 起分叉（8k 第 10 个）——
所以它只是"吞吐优先"的显式选项，默认不给。两条会 abort 的组合（`-ub 2048`、`-lm none` @128k）写进了
`engine/serve/planner.py`，用 `python3 -m engine.cli.plan_run --ctx 131072` 取行军 flag。
批不是杠杆（±1.5%），这条也一并划掉了。

### `-t`（CPU 线程）不是杠杆（2026-12-09）

31,933 token 单请求，`-ngl 99`，只改线程数：

| 臂 | 后端实际 `n_threads` | 预填 t/s | 生成 t/s | GTT 峰值 |
|:--|--:|--:|--:|--:|
| 默认（不给 `-t`） | 16 | **511.83** | **22.01** | 73,733,189,632 |
| `-t 8` | 8 | 506.03（−1.13%） | 22.17（+0.73%） | 同上 |
| `-t 32` | 32 | 505.00（−1.33%） | 22.09（+0.35%） | 同上 |

两个方向都比默认略慢，偏离在 2% 阈值内，GTT 逐字节相同。`-ngl 99` 把层全交给 iGPU 之后，31,933 token
那 62 秒不在 CPU 上——加到 32 线程没有可并行的活。与上面「批不是杠杆」同一类结论：**这个形状不吃 CPU 线程**。
所以 `-t` 不写进 planner 的 flags；没测的是 `-tb`、`--mlock`、NUMA 绑定（那是另外的臂，一条都没跑）。
证据 `e3/cputhreads/`。


## S3 多槽与 256K/512K 实测（2026-12-07）

一台机、一个 2 槽后端（`-np 2 --kv-unified-per-slot 262144`）。同一批 2 条 × 64 token：

| 形状 | 每流 decode | 合计 |
|:--|--:|--:|
| `-np 1`（排队） | 22.6 / 22.7 t/s | 9.53 t/s |
| `-np 2`（并行） | 17.4 / 17.9 t/s | 10.14 t/s（**1.064×**） |
| `-np 4`（128K 槽） | 6.4–12.8 t/s | 12.05 t/s（1.26×） |

**多槽买的是容量，不是吞吐**：每流 0.77×（2 槽）到 0.3–0.6×（4 槽）。512K **起不来**——接受 RoPE 之后被内核
OOM kill（15.1 GiB KV + 87.2 GiB 权重）。ngram 自投机 0.92×（id 相同但没收益）。

真 router + 双槽：前缀命中 `prompt_n 2175 → 11`、墙钟 4.39 → 0.54 s；但**同机空槽不是隔离**——
长预填期间短请求要 43.3 s，所以快车道改成"优先选没有长预填的后端"，即跨机。
细节与不声称见 [ADR-0024](../docs/decisions/0024-serving-slots-and-256k.md)，证据 `e3/s-line/s3/`。


## S4 跨机与 512K 实测（2026-12-07）

| 项 | 数 |
|:--|:--|
| 长预填期间的短请求 | 同机 **43.3 s** → 跨机 **0.060 s** |
| 512K（RoPE + `-fa on -ub 256`） | 起得来；GTT **81.65 GB**；id 与 256K 不同 |
| 双机各 58,928 token 并行 | 330 / 318 t/s，墙钟 **187.7 s** 对单机 **182.0 s**（1.03×） |

**槽池按请求大小配**：58,928 token 的预填在池子 262,144 时把两台都弄死，`-c 65536` 通过。
2026-12-08 把这条规则在档位表里补完：`slot_plan` 默认一条请求一个槽（58,928 现在拿到
`1 × 65_536`，就是量过通过的那个池；235,885 从池 524,288 收到 262,144），并发要显式
`--slots N`，`4 × 256K` 因此改需 `--slots 4 --allow-output-change` 两个旗。
池子改小**不**让 235K 的 `-fa off` 装得下——B 线在 `-np 1 -c 262144 -fa off` 上就被 OOM 杀了。
细节见 [ADR-0025](../docs/decisions/0025-crossbox-fastlane-and-512k.md) 的 2026-12-08 追加节，
证据 `e3/s-line/s4/`、`e3/b-line/`。


## 下一步

服务层现在的形状是：能编排、能流式、过载有确定答复。剩下的三件都不是"再多跑一次 A/B"，而是**先要有判据**：

- **真实负载**：混合长度、长跑、p99。前提是先有客户端与 SLO——现在所有数字都是"形状通过"，不是"负载通过"。
- **512K 的消费者**：`-fa on` 下起得来（S4），但那只值 pp compute buffer 那份代价，换谁的需求还没答案。
- **每箱多槽挑档**：1 槽买吞吐、4 槽买容量（上面的表），但还没有按真实请求形状选过档。

E1/E2/E3-min 那三条老线的位置没变：长上下文 KV 分页停在"整份搬迁代价已知、按段分页未做"；容量线停在
双机分片的 53.692%；**速度线已按判据停表**，重开需要新判据或更多机器。

trace 侧的下一个真实增量仍是 qwen4exp 的复现件与它的量化 A/B——那要另一台有第二条量化线的机器，不需要改代码。



