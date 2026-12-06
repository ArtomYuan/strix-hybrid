# ADR-0020 — E1b 的 output-identity：换专家放置会改采样 token 序列，且与计算路径不可分

**Date:** 2026-12-06
**Status:** accepted（2026-12-06 合并，PR #34；判据预注册于第一腿启动之前，结果见 §实测）

## Context

E1b 在 [ROADMAP](../../ROADMAP.md) 与 [engine/README](../../engine/README.md) 里记的是：

> "moving a tensor group lower does not change output token-for-token" —— measured 半边 COMPLETE，
> output-identity 半边**未验**；证据只到专家 slab 字节级（3072 个专家单元 sha256 全等）。

也就是说，库里已经有「放置不改变**字节**」（E1a），缺的是「放置不改变**采样序列**」。P1 的 id 腿
（[ADR-0019](0019-performance-line.md) §id 对照）已经把通道打通：本构建的 `llama-cli` 没有 ids 出口，
`llama-server` 的 `/completion` + `return_tokens` 能拿到 sampler 的原始 token id。把 P1 的 KV 臂换成放置臂就能验。

**起腿前要认下来的混杂。** `-ncmoe N` 不是在两个同样空闲的地方搬字节：它把前 N 层的 `ffn_*_exps` 放进 CPU buffer
（`params.tensor_buft_overrides`，`common/arg.cpp:2741`），于是**落点、计算设备、内核实现、图切分**一起变。
所以「A 臂一致」比「放置无关」更强；「A 臂不一致」**不能**直接归因到放置。要分开，需要一条
「权重在 host、计算仍在设备」的臂——这条臂在这个 build 里不是现成的（见 §实测 4）。

## Options

1. **设备级放置臂**：`-ncmoe 0 / 8 / 16`，同一请求、贪心 256 token、只换放置参数。接受它的复合性，
   结论按「复合变化」写。
2. **同设备纯放置臂**：用 `-ot` 把同一批专家张量指到设备自己的 host buffer 类型（`ROCm_Host`）。
   需要 3 行 fork 补丁：`-ot` 的 buffer 类型表只枚举 `ggml_backend_dev_buffer_type`（`common/arg.cpp:232`），
   host 类型没有名字可达。
3. **不跑**，继续记「未验」。否决：通道现成，成本约 30 min。

## Decision

先按 1 跑 A0/A8/A16；判据先写死。A 组不一致时再打 2 的补丁、补一条 A0'（补丁构建，证明补丁惰性）与 B8（host buffer、
同一批张量），用 B8 回答「放置本身」。B8 若成立，主张可以窄写成「同设备纯放置无关、换设备不保证」；
B8 若不是一条独立路径，就只能写「离开设备 buffer 会改输出，且落点与计算路径不可分」。

## 预注册（2026-12-06T12:52+08:00，第一腿启动之前）

完整件在 `e3/p-line/e1b/preregistration.md`（sha256 `dddeb14d…`）。要点：

- 臂：A0 `-ncmoe 0`、A8 `-ncmoe 8`、A16 `-ncmoe 16`；每臂 2 腿；B8 条件触发（`-ot` 到 `ROCm_Host`，同 8 层）。
- 请求：ctx **4,096**（该 build 的 server 把槽上下文截到 `n_ctx_train`；这样不必 `--override-kv`）、
  prompt = 确定性填充 `0.90·4096`（3,625 token，sha256 `cfe4b73b…`）+ 固定续写尾巴、
  `n_predict 256, temperature 0, top_k 1, seed 13, cache_prompt false, return_tokens true`。
- 判据：C1 同臂两腿 256/256 全等；C2 臂生效三条（loader 的 `CPU model buffer size`、GTT 峰值降幅、host RSS 升幅）；
  C3 A0 vs A8/A16 各 256/256 全等；C4 `n_ids == 256`。
- 决策表：A 全等 ⇒ 升级 E1b；A 不等且 B8=A0 ⇒ 窄写；A 不等且 B8≠A0 ⇒ 负结果；B8 无效 ⇒ 只证明「换设备会改输出」。
- 预测（先写下来）：A8/A16 与 A0 大概率不一致。

## Methods（可复算）

单腿（`e3/p-line/e1b/harness/e1b_run.sh <arm> <leg> 256`，器械在 `harness/e1b_id.py`）：

```
llama-server -m olmoe-1b-7b-0924-q4_k_m.gguf -ngl 99 -c 4096 -b 512 -ub 512 -np 1 \
  -ctk f16 -ctv f16 -fa off -fit off -v --host 127.0.0.1 --port 18080 --seed 13 \
  [-ncmoe N | -ot "<pattern>=<buffer type>"] [--load-mode none]
```

- 每腿 0.2 s 采 `/sys/class/drm/card0/device/mem_info_gtt_used` 与 `/proc/<pid>/status` 的 `VmHWM`，取峰值；
  同时抓 loader 的 `model buffer size` 行与 `sched_reserve` 的 splits。
- 比较用 `harness/e1b_idcmp.py`，比较逻辑沿用 `ref/p1_idcmp.py` 的 `compare`（`identical` / `first_diff` / `n_diff`）。
- 机器与构建：host-a（32 核 / 124 GiB UMA / gfx1151）、`~/src/llama-k1/build-k1`（2026-12-05 10:37 的树）、
  同一模型（4,213,511,776 B）。原始件在 `e3/p-line/e1b/raw/`。

## 实测（2026-12-06，同一台机器、同一构建、同一 prompt）

| 臂 | 参数 | ROCm0 / ROCm_Host 模型 buffer | GTT 峰值 | host RSS 峰值 | 图 splits（pp/tg） | CPU 峰值 | gen t/s | ids_sha256 |
|:--|:--|:--|--:|--:|:--|--:|--:|:--|
| A0 | `-ncmoe 0` | 3961.35 / 55.27 MiB | 5,375,946,752 | 582,716 KB | 2 / 2 | 110% | 43.2 | `6757d1f0…` |
| A8 | `-ncmoe 8` | 2101.35 / **1915.27** MiB | **3,446,566,912** | **2,489,428 KB** | **26 / 18** | **1090%** | 39.2 | `a0680802…` |
| A16 | `-ncmoe 16` | 241.35 / **3775.27** MiB | **1,496,215,552** | **4,394,452 KB** | **49 / 34** | – | 37.2 | `ec1d7f81…` |
| A0' | 无 override、`--load-mode none`（补丁构建） | 3961.35 / 55.27 MiB | 5,375,946,752 | 583,256 KB | 2 / 2 | – | 43.7 | `6757d1f0…` |
| B8 | `-ot "blk\.[0-7]\.ffn_(up\|down\|gate\|gate_up)_(ch\|)exps=ROCm_Host"`、`--load-mode none` | 2101.35 / 1915.27 MiB | 3,446,566,912 | 2,489,600 KB | 26 / 18 | – | 39.3 | `a0680802…` |

每 2 层 GTT −460 MB / host RSS +480 MB（[ADR-0019](0019-performance-line.md) 的 P3 实测）在这里是 8 层
−1.93 GB / +1.91 GB、16 层 −3.88 / +3.81 GB，方向与量级都对得上 ⇒ 臂不是空操作。

**逐 id**（256 个位置）：

| base | other | 完全相同 | 首个分歧 | 不同位置数 |
|:--|:--|:--|--:|--:|
| A0 leg1 | A0 leg2 | **是** | – | 0 |
| A0 | A0'（补丁构建） | **是** | – | 0 |
| A0 | A8 | 否 | **75** | **175 / 256** |
| A0 | A16 | 否 | **44** | **197 / 256** |
| A0 | B8 | 否 | 75 | 175 / 256 |
| A8 leg1 | A8 leg2 | **是** | – | 0 |
| A8 | B8 | **是** | – | 0 |
| A8 | A16 | 否 | 44 | 208 / 256 |
| A0（64 token 探针） | A8（64 token 探针） | **是** | – | 0 |

分歧不在第一个 token：A8 在 index 75 处 `15 → 342`（前三个 id `247, 23367, 1873` 相同），A16 更早，index 44。
64 token 的探针腿两臂逐 id 相同，说明差异是累积到第 64–75 个采样之间才翻掉一个贪心选择。

## 判据逐条

| 编号 | 判据 | 结果 |
|:--|:--|:--|
| C1 | 同臂两腿 256/256 全等 | **PASS**（A0/A8/A16/B8 全部） |
| C2 | 臂生效三条同时成立 | **PASS**（buffer 账 +1860 / +3720 MiB；GTT −1.93 / −3.88 GB；RSS +1.91 / +3.81 GB） |
| C3 | A0 vs A8、A0 vs A16 各 256/256 全等 | **FAIL** |
| C4 | 每臂 `n_ids == 256` | PASS |
| B8 门槛 | `ROCm_Host model buffer ≈ 1.95 GB` 且生成速率在 A0 的 ±10% 内 | 前半 PASS（1915.27 MiB）；**后半 FAIL**（39.3 对 43.2 = −9.0%，落在 A8 的 −9.2% 上，说明计算没留在 GPU） |

## B8 不是一条独立的放置路径（这条决定归因能写多远）

B8 与 A8 在四个互相独立的量上完全相同：host buffer 字节、图 splits（26/18）、ids 序列、生成速率。
读源码得到的解释：`-ncmoe` 把张量 override 到 CPU buffer 后，loader 用
`select_weight_buft(…, buft_list_cpu)` 把它们落到**设备自己的 host buffer**（`llama-model-loader.cpp:1332`）；
直接 `-ot …=ROCm_Host` 落到的就是同一个 buffer 类型。两者于是给出同一张被切开的图。

也就是说：**这个 build 里没有「权重在 host tier、计算仍在设备」的可达配置。** 一旦专家离开设备 buffer，
MoE 矩阵乘就换到 CPU 侧实现（CPU 峰值 110% → 1090%、图 2 → 26 段、gen −9%）。

对照：L 线的 `-nkvo`（整份 KV 落 host、attention 内核不变）输出不变（`engine/README.md` KV 节）。
同样是 host tier，KV 那条只换落点不换内核，输出守住了；专家权重这条换不出「只换落点」的形态。

## 结论

1. **事实：把专家权重从设备 buffer 移到 host buffer，采样 token 序列会变**，而且可复现
   （同臂两腿逐 id 相同）。8 层首异 index 75（175/256 不同），16 层首异 index 44（197/256 不同）。
2. **不能把这条差异单独归因到「放置」**：host tier 与 CPU 计算在 这个 build 里不可分，B8 就是证据。
3. 所以 E1b 原本的写法（"moving a tensor group lower does not change output token-for-token"）在唯一可达的形态上
   **不成立**；仍然成立的是 E1a 的字节级不变性——**字节不变不蕴含 token 不变**。
4. 对 E2/E4 的含义：E2 的命中率是 LRU 字节账目（模拟），不依赖 token 级；E4 的 `ndiff = 0` 是它自己测的合并路径
   （零浮点合并、slot 序不变），也不依赖 tier 放置。**要撤回的是任何「把专家搬到更低 tier、输出照旧」的推论**，
   包括把 E1a 的字节结论顺手当成输出结论的读法。

## Consequences

- `ROADMAP.md` 的 E1b 与状态板、`engine/README.md` 的已知缺口第 2 条改写：output-identity **已验，负结果**，
  并把「字节级」和「token 级」分开写。
- 放置计划不能再假设「换 tier 不改输出」：要按输出等价性验，而不是继承字节级结论。
- 任何未来的「专家落 host / 落远端」方案（EP 的本地优先、容量线的分片）都要把这条负结果当作前置条件；
  E4 已合并的合并路径不受影响（它测的是零浮点合并）。
- fork 侧的那 3 行补丁（`-ot` 的 buffer 类型表加 host 类型）keep-out-of-git；它只让「指到 host buffer」可从命令行表达，
  **不改变**默认行为（A0' 逐 id 复现 A0）。

## Not claimed

- 一个模型（OLMoE-1B-7B q4_k_m）、一份构建、一台机器、4,096 上下文、一份确定性合成 prompt、256 个贪心 token。
- 只比 sampler 的 id 序列，不比 logits 相等；256 token 前缀相同不证明更长序列相同（本轮的 64 token 探针反而说明
  分歧是累积出现的）。
- 不声称「CPU 计算的数值一定与 GPU 不同」是唯一成因：本轮只证明了落点、图切分、CPU 计算三者在这条路径上同时变化。
- 不声称换设备一定改输出（P1 的 KV 量化臂改了 KV 位宽也改了输出，那是另一条轴）。
- 不声称 `-nkvo` 在别的上下文/模型上同样守得住输出（那是 L 线的单点观测）。
- 没有温度/top-p 采样、没有多槽并发、没有第二个量化线、没有第二个 prompt。
- 补丁前构建的 `libllama-common.so` sha 没有留下；二进制层的一致性靠 A0' 与 B8≡A8 的行为层证据补。

## Revisit trigger

- 出现能把专家权重放在 host tier 而计算留在设备的构建/路径时（例如 kernel 支持直接读 host 指针、或 scheduler 有
  "host weight, device compute" 的显式策略），重跑 B8；那时「放置本身」才第一次可测。
- 引擎侧有了自己的前向路径（不再借 fork）时，用同一份判据在引擎内复验。
- 需要把这条负结果外推到 q2_k / 别的模型 / 长上下文时，按 §Methods 的最小集重跑，不要外推。
