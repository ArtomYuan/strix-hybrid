# engine/ — 已落地的部分（E0）

ROADMAP 见根目录 [ROADMAP.md](../ROADMAP.md)。这里只有 E0 的东西：**GGUF/GSQ-RCO 逐张量加载** 与 **Placement 规划**。
`parallel/`（TP/EP）与 `backend/`（ggml 适配）按 E3/E4 落地，目前不存在——不要在这里找。

## 模块

```text
engine/loader/quanttypes.py   ggml 类型表（block_size, type_size）→ 每根张量的精确字节数；非标准类型直接拒绝
engine/loader/gguf.py         GGUF v2/v3 头 + KV + 张量信息表解析；gate() = E0 闸门
engine/loader/gsq_rco.py      调度单元：把 bulk 3-D 专家张量按 expert 切成字节段；非均匀性报告
engine/core/placement/plan.py 成本模型：hotness/bytes 排序，VRAM → RAM → SSD，记账必须精确
engine/cli/scan_gguf.py       命令行：跑闸门、出计划、写 json/md
engine/tests/                 合成 GGUF（故意混合 6 种量化类型 + 两组不同类型/体积的专家）+ 16 项断言
```

依赖：只用标准库。任何有 `python3` 的机器都能跑（实测 py3.12 与 py3.14）。

## 怎么跑

```bash
make engine-test                                  # 或 python3 -m unittest discover -s engine/tests -t .
python3 -m engine.cli.scan_gguf 某个.gguf --vram 24 --ram 96 --json plan.json
python3 -m engine.cli.scan_gguf 某个.gguf --gate-only     # 只要闸门结论；退出码 0=过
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

## 已知缺口（诚实记录）

1. **LAN 上没有 GSQ-RCO 件**（两台机器全盘 `*gsq*`/`*rco*` 检索只有系统噪音）。所以「非均匀量化」这条真实信号目前**只用合成件验证**：16 个专家单元、2 种量化类型、单专家 688 128 B vs 1 114 112 B（spread 1.619）、每元素 0.328–0.531 B。真实 GSQ-RCO 件到位后重跑闸门即可，代码不用改。
2. 真实件里看到的类型只有 F16/BF16/F32 三种组合；IQ*/K 系（Q2_K、Q4_K、Q6_K、IQ4_XS…）由合成件覆盖。等拿到 Q4_K_M 一类的社区量化件，把文件放进 `ENGINE_GGUF_SAMPLE` 就能进闸门。
3. Placement 的 `hotness` 现在是先验（默认 attention/KV/norm 热、专家冷），**不是实测命中率**。E1/E2 的产出就是把先验换成实测。

## 下一步（E1）

`engine/core/placement/plan.py` 已经有了：字节记账精确、按 benefit/byte 排序、小专家优先常驻（`test_smaller_experts_are_cached_first` 就是 ADR 0010+0012 那条机制的断言）。
E1 要做的是把「先验常驻数」换成「实测命中数」：加淘汰/提升计数器，固定预算下报告命中率与字节口径。
