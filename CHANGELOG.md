[English](CHANGELOG.en.md) | [简体中文](CHANGELOG.md)

# 更新日志

## [Unreleased]

- **勘误（2026-12-10）——Strata 不只有分层，它有一整套下层；同机预填差 4.75×。** ADR-0013 原把 Strata
  定性为"设计中心是单机内资源分层的引擎"，现场核对下来那只描述了它的中层：构建树里有它自己编的
  `libstrata_prefill`/`libstrata_kernels`、`strata-dequant`/`strata-device` 目标，llama.cpp 只是被 vendor
  的依赖；kernel 符号里有块稀疏打分（`block_scores_multi_kernel`、`qsa_gate_apply_f32_kernel`）与 int8 KV
  解码（`decode_attn_i8_split_kernel`）；日志自报 hipBLASLt 按 90 个形状调参与 `norm+rope 一趟`。同机同权重
  实测预填：32K **524.7 对 1130.8 t/s**、128K **303.5 对 1192.6**、235K（L6 语料）**206.1 对 979–1067**。
  把我们的曲线拟合成 `1/rate = a + b·position`（a=1.41 ms/token、b=2.9e-5）可知 235K 处 79% 的时间是
  位置项；Strata 基本不衰减。差距两块（底价 1.66×、长上下文 ~2.8×）都在下层。我们这边可调的旋钮已量完：
  `-ub` ×4 只 +3.7%、int8 KV −0.6%、`FORCE_CUBLAS=ON` −41%，且 llama.cpp 在本机已在用 256B WMMA。
  ADR-0013 追加一节，把"价值在调度"的适用条件写成"下层不掉队时"。证据 `e3/strata/`。
  **Stage 0 微基准（同日）**：模型真实形状上 rocBLAS fp16 GEMM 合计 **32.02 TFLOPS**，折算预填上限
  **0.205 ms/token = 4,870 t/s**；Strata 约 1,200（24%），我们 707（**14.5%**）。所以下层确实有空间，
  且空间在 GEMM——不是"换矩阵核心"（llama.cpp 已在用 256B WMMA），而是**把 4-bit 权重打包成 GEMM 友好的
  布局再算**。

- **混合负载（2026-12-10）——两台机买的是排队不是算力，而默认 30 s 超时会把长请求饿死。**
  24 条三档请求（2–235K token，合计 621K）一次性全发、全流式：双机墙钟 **1388.4 s** 对单机 **2042.0 s**、
  **1.471×**（两条腿各在冷缓存下跑一次）。两臂的**预填速率一致**（短 618/612、中 531/530、长 230/233 t/s）——
  单条 235K 自身就要 **1134 秒**、不可拆，所以墙钟下限由最长那条决定；第二台压下来的只是排队
  （235K 那条 907.1 → 230.1 s，中档 225.5 → 101.7 s）。过载打到 40 条：**30 次 503 全是等待超时**，
  `queue_max` 一次没触顶，而 235K 那条请求自己也在这 30 条里——`queue_timeout_s` 该按最长预填时间定，
  不是按短请求的忍耐度定。另纠正一处口径：`short_chars` 是 32,000 **字符**，约 6.5K token，此前写的
  "~8K token"偏大一档；真短请求（≤4K token）的 TTFT p95 双机 29.6 s、单机 68.8 s。ADR-0029 追加一节，
  `engine/README` 增「真负载」一节，`router.py` 的 `short_chars` 注释同步更正。证据 `e3/loadmix/`。

- **勘误（2026-12-01 的结论，2026-12-09 补记入库）——GSQ-RCO 第 6 片不是缺失，是命名。** 本文件的旧条目、ADR-0016/0017/0018、
  `engine/README.md` 此前都写着「两台机器都没有该片」「三份清单自身只有 5 项」「算术不闭合（1042 对声明 1043）」——三句都不成立：
  该片以 engram 表的形式发布（文件自带 `split.no=5`、`split.count=6`、`split.tensors.count=1043`、`n_tensors=1`），
  `SHA256SUMS`/`sizes.expected`/`verify.log` **三份清单各有 7 项且包含它**（sha256 `3dac4c54…`、110,595,290,816 B、`OK`），
  按 `-00006-of-00006` 命名后 **6/6 在盘、张量合计 1043 == 声明 1043**，llama.cpp 以 `vocab_only` 加载通过
  （`size=265,815,340,768`、`params=748,494,643,824`）。漏掉的唯一原因是**文件名不带分片后缀**，按模式发现时被静默跳过。
  仍然成立的是：整集 265.8 GB（247.57 GiB）装不进 124 GiB 单机，所以 G12 的卡点从「缺片源」变成「单机装不下」。
  已发布的段落一律不改写，勘误以 ADR-0016/0017/0018 末尾的追加小节记录；`engine/README` 的 GSQ-RCO 表行与口径②同步更正。
  这条结论 2026-12-01 就写好了，但只存在于一个被关闭的分支（`fix/gsqrco-shard6-errata`，PR #18）上，一直没进主线。

- **流式的正式测量与状态板收口（2026-12-09）——一条判据第一次没过，查出是心跳跳拍。** 235K 经 router：
  TTFT **1148.5 s** 对后端自己的 `prompt_ms` 1,148,422 = **1.0001**（TTFT 就是预填时间，客户端拿不到更早的
  字节）；2/4/8 条并发流对直连 **0.9954 / 1.0002 / 1.0093**、每档 N/N 完成；中途断开到槽回 0 **8.2 s**。
  预填期间相邻帧最大间隔第一次测到 **9.884 s**（判据 ≤6 s）——不是抖动，是心跳线程「醒来发现差了几毫秒就
  `continue`」，于是整拍丢失、下一拍再等一整个间隔；按 15 s 配置就是 30 s 静默，对按 30 s 计时的客户端直接判死。
  改成等「`_last + every` 那一刻」之后重测 **5.0 s**，旧数字保留在 findings 里不覆盖。顺带记两条：
  后端自己每 30 s 也发一个裸 `:` 注释（所以 5 s 心跳是**收紧**而非补缺）；`-t`（CPU 线程）在 31,933 token 上
  是**负结果**（默认 16 / `-t 8` / `-t 32` 预填 511.83 / 506.03 / 505.00 t/s，GTT 逐字节相同），与「批不是
  杠杆」同类。ROADMAP 增三行并把「下一条安全动作」从"还剩两件事"改成"三件都要先有判据"，`engine/README`
  增「流式转发与过载」「`-t` 不是杠杆」两节、重写「下一步」。证据 `e3/stream/`、`e3/stream2/`、`e3/cputhreads/`。

- **过载有确定的答复（2026-12-09）——队列有上限、等待有超时，进不来就是 503 加 `Retry-After`。**
  `SlotPool.acquire` 原本**没有超时**：第 N+1 条请求会一直排着，客户端自己的超时先触发，看起来像服务挂了，
  而服务端还在占着连接与线程排队。现在 `serve.json` 的 `limits` 写 `queue_max`（默认 32）与
  `queue_timeout_s`（默认 30 s），队列满即**立即** 503、超时也 503，两者都带 `Retry-After`，body 给
  `waiting` 与 `retry_after_s`。关键的一处结构是**准入必须在写任何响应字节之前完成**：生成器体是惰性的，
  所以 `open_stream()` 拆成「先 `_prepare()` 拿槽、再返回帧迭代器」两步——否则流式请求的排队超时只能表现成
  「200 之后被掐断」，客户端看不出这是过载。非流式路径走同一个 `_prepare`，因此也不再无限挂起。
  `/stats.counters` 增加 `rejected_full` / `rejected_timeout`。已知缺口写进 ADR：`queue_max` 是按后端计的，
  两台同时满时总排队量是单机的两倍。ADR-0029 转 accepted 并追加「过载」一节。

- **流式转发（2026-12-09）——客户端第一次能拿到 TTFT，长预填期间每 5 秒有帧，断开能停住后端。** ADR-0029。
  之前 router 只会把后端响应整段 `read()` 完再吐一个 JSON：一条 235K 的请求要空等 19.2 分钟，而桌面 webview
  在 60 秒静默后已经把请求判死——**后端给出答案时客户端早就不在了**。现在 `stream: true` 的请求原样透传
  SSE，`data:` 行只旁路解析记账；响应无 `Content-Length`、不用 chunked、`Connection: close` 定界；预填期间
  每 5 秒一帧 `: beat` 注释。探测（`e3/stream/probe-findings.md`）先修正了两个假设：这个构建的 `/completion`
  **不发 `data: [DONE]`**，末帧是 `{"stop": true, ..., "timings": {...}}`；`timings` 拿得到。取消是这一格的
  真正难点，三处都错过：关闭下游连接**不会**停住后端（直连实测 `resp.close()` 后端继续算，`shutdown(2)`
  3.3 s 才停）；静默期没有东西可写，只有心跳会撞上死连接，所以「心跳失败」必须是一个动作而非一行日志；
  abort 之后的异常先后遇到 `BrokenPipeError` / `ConnectionAbortedError` 与 `AttributeError`，记账现在统一在
  `finally` 里看 `stream.aborted`，不依赖哪条例外先到。实测：短请求 TTFT 0.173 s；31,933 token TTFT 62.08 s、
  其间 13 帧心跳；取消 10.05 s 停住（beat 5 s × 2 + 后端反应 3.3 s）。顺带发现后端自己每 30 s 发一个裸 `:`
  注释——5 s 心跳是把 60 s 那条客户端线**收紧**，不是补一个后端缺失的功能。每请求一行 JSON 落 stderr，
  `/stats` 增加 `counters`。证据 `e3/stream/`；ADR-0029 同时记下运行时边界（这一层什么时候才该换语言，
  判据是并发连接数与路由开销，两条都没到）。

- **计划直接写成部署配置（2026-12-08）——`plan_run --serve-config`，抄错这件事消失。** ADR-0028 让 router
  能在启动时**核对**计划，但计划仍要有人手抄进 `serve.json`，核对拦住的是抄错、不是抄。现在
  `plan_run --ctx 262144 --slots 4 --allow-output-change --base serve.json --serve-config out.json`
  直接把档位写成每个上游的 `plan: {slots, ctx_per_slot, fa}` 并去掉裸 `slots`（一个来源），产出恰好是
  `serve.py` 启动时会核对的那份数据。`--base` 与 `--serve-config` 成对出现，必需 base 是因为 fingerprint
  （模型 sha、构建 id、ctx、KV 类型）属于部署数据。两条拒绝：**RoPE 档一律不写**（plan 表达不了
  `--rope-scale`，而 `check_plans` 只看 `total_slots` 与 `n_ctx`，会把没开 RoPE 的后端当成合规——核对器
  看不见的，生成器必须自己拒）；`planner.problems()` 非空时不写。ADR-0028 追加节；纯代码 + 文档，无新测量。

- **文档欠账清偿（2026-12-08）——三个 ADR 转 accepted，部署口径补上「每箱几槽」。** ADR-0021（E5-1 负结果）、
  ADR-0022（S1，六条判据全过，并已追加长上下文与缓存账目）、ADR-0028（计划驱动部署，随 PR #45 合入）三份的
  状态行仍写着 `proposed`，与库内实际不符——按「合并后转 accepted 跟在下一次 PR」这条规矩，本次一并转
  `accepted`，并同步 `docs/decisions/README.md` 的三行。同时补上部署口径里一直空着的那条：**每箱 1 槽 × 256K
  买吞吐**（本轮 8 条 31,933 token 并发：单机 523.88 s → 双机 **2.011×**），**每箱 4 槽 × 256K 买容量**（必须
  `-fa on`，ADR-0027 与 R4），两者不是一回事——多槽不买吞吐（`np=2` 每流 0.77×、`np=4` 合计 1.26×，ADR-0024）。
  纯文档改动，没有新测量；证据仍指 `e3/dual2/`、`e3/router4/`。

- **双机双副本 · 长上下文（2026-12-08）——ADR-0022 最后一个未测格子补上。** 两台现在各有 IQ4_XS
  （四片逐片相同），三格都经 `engine/cli/serve.py` 发出：①两台各 1 槽 × 256K，8 条 31,933 token 并发，
  单机 **523.88 s** → 双机 **260.51 s = 2.011×**（两台各 4 条，518 个采样里 517 个两台同时忙），
  每请求 p50 **163.76 s** 对单机 **293.29 s**；这与 ADR-0022 在 olMoE/4,096 上的 1.995× 几乎相同——
  两台各有自己的总线，长度不改这条系数。②单条 235,885 token 两条经 router 同时发，分别落到两台：
  **1147.1 / 1137.9 s**、GTT 均 73.73 GB（这是请求墙钟，不含 150–180 s 装载；加回去 1323 s 仍过判据）。
  ③256K 的文档级缓存**经济**：槽文件 **7.61 GB**、save **2.62 s**（约 2.9 GB/s）、同 `X-Doc-Id`
  重问 **2.4 s**、`prompt_n` 235,886 → **4**（1/482），生成内容逐字相同——比 ADR-0022 在 3.6K 上的
  2.4 倍划算得多，上下文越长越划算。ADR-0022 追加节，证据 `e3/dual2/`、`e3/kvcache256/`。

- **远端节点不再「删不掉文件却丢掉索引」（2026-12-08）。** 一条 256K 槽文件 7.61 GB，64 GiB 预算
  只装 8 个文档，于是 ADR-0022 列的已知缺口「远端淘汰没做」立刻咬人：`local: false` 的节点上
  `evict()` 删不了文件，原实现却把索引条目丢掉——盘在长、账本忘了它。现在远端节点超预算就**拒绝保存**
  （`engine_cache.save_refused` 说明原因），`evict()` 对远端不再丢条目而是返回空，`/stats` 增加
  `over_budget`。本机 `local: true` 行为不变（照旧淘汰并删文件）。

- **部署配置由计划驱动（2026-12-08）——启动时向后端核对，不一致就拒绝启动。** `planner` 给的是一份计划
  （几个槽、每槽多少上下文、要不要 FA），`router` 吃的却是 `serve.json` 里一个整数 `slots`，两者没有引用
  关系。这个漂移已经发生过一次（ADR-0022 写「每后端一个在飞请求」，而 `serve.json` 示例写 `"slots": 2`），
  代价不对称：写大了会把请求塞进后端不存在的槽。现在上游块可以写 `"plan": {slots, ctx_per_slot, fa}`
  （覆盖裸 `slots`），`router` 启动时读后端自己的 `/props` 核对 `total_slots` 与每槽 `n_ctx`，不一致就
  **拒绝启动**并逐个报「哪个后端、计划说什么、后端报什么」；后端只是不可达则**警告后继续**——router 要能
  绕开掉线的机器（S4 A4）。`fa` 不核对（`/props` 不报它）。`plan_run --json` 增加 `fa` 字段，于是它的
  `{slots, ctx_per_slot, fa}` 可以直接粘进 `serve.json`。`router.stats()` 每个上游多一个 `plan` 字段。
  [ADR-0028](docs/decisions/0028-plan-driven-deployment.md)；4 槽经 router 已实测通过（`e3/router4/`）。

- **planner 档位按请求配（2026-12-08）——「池按请求大小配」补完，默认一条请求一个槽。** ADR-0025 §Decision 3
  定了这条规则，但 `slot_plan` 的实现取的是「最并发」：档位表按 `ctx_per_slot` 升序取第一个装得下的，槽数是
  顺带得到的，不是有人挑的。实例就在 S4 自己的数据里——58,928 token 的请求改前拿到 `4 × 65_536`（池 262,144），
  正是量到「两台都死」的那个池；`-c 65536` 通过的那条腿折成档位是 `1 × 65_536`（池 65,536）。现在 `slot_plan`
  默认一条请求一个槽，并发要显式 `--slots N`；档位表补 `1×64K` / `1×128K` / `1×256K` 三条单槽档（都是量过的
  形状，`2×64K` 与 `2×128K` 没量过，不进表）。235,885 的请求因此从池 **524,288**（请求的 2.22 倍）收到
  **262,144**（1.11 倍）；`--allow-output-change` 与 `--slots` 分家，`4 × 256K` 改需两个旗一起给。
  **池子改小不解 235K**：B 线 B0-1 的 `-np 1 -c 262144 -fa off` 已被内核 OOM 杀掉，235K 的死因是 `-fa off`
  装不下，长上下文的约束是 ~13.5 GiB 的 pp compute buffer（与 C1 同一个数）。
  [ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md) 2026-12-08 追加节，证据 `e3/s-line/s4/`、`e3/b-line/`。

- **B 线：235K 双机补测（2026-12-08）——S4 的「判据降级」补上了。** 两台机各发一条 235,885 token 请求、同时发：
  host-a **1286.8 s = 1.020×**、host-b **1224.4 s = 0.971×**，各自对同 instrument 的单机基线（1261.3 s），
  GTT 峰值三腿都是 **73.73 GB**（天花板 128.85 GB）⇒ 判据「每台 ≤1.15×」**满足**，两台互不拖累。
  一个必须连同结果写的前提：**必须 `-fa on`**——`-fa off` 三次尝试全被内核 `global_oom` 杀掉
  （`llama-server` 把预填跑完后死在出第一个 token 时，峰值 108.92 GB；`llama-cli` 571.9 s 被杀，峰值 111.05 GB），
  而 managed 内存只有 122.9 GB、`Swap: 0`。`-fa on` 的同一条腿只要 73.73 GB。
  [ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md) 追加节，证据 `e3/b-line/`；
  顺带把 ADR-0027 的状态转 accepted。

- **C 线容量（2026-12-08）：4 槽 × 256K 只有 FA 生效才装得下。** 三条 fit 腿在 host-a 上各测一遍
  （`-np 4 --kv-unified-per-slot 262144`，KV 池 1,048,576 token，天花板 128.85 GB）：f16 + `-fa off`
  **起不来**——KV 池装进去了，2 min 18 s 时 13,817.34 MiB 的 pp compute buffer `cudaMalloc failed`；
  f16 + `-fa on` **起得来**，4 条并发 6,413 token 请求全完成、GTT 峰值 **98.96 GB**；KV q8_0 + `-fa on`
  86.05 GB 也能跑，但**不引入**（多省 13 GB、decode 少 37%，而 f16+FA 已经够）。`planner` 增一档
  `4 × 256K`（带 `-fa on`）——现需 `--slots 4 --allow-output-change` 两个旗，见上一条。
  [ADR-0027](docs/decisions/0027-four-slots-at-256k.md)，证据 `e3/c-line/`；顺带把 ADR-0026 的状态转 accepted。
- **Q 线质量判据（2026-12-08）：`-fa on` 与 KV q8_0 在 262k 五档检索上都掉不了档。** 判据沿用 L6/ADR-0019
  的五档检索（235.9k token 语料，与 L6 逐档同 sha），在同一构建（`b1-79c69f4`）上补两个臂：Q0 f16+`-fa off`
  基线、Q1 f16+`-fa on`、Q2 KV q8_0+`-fa on`，15 腿全部 rc=0。三臂都是 **H1/H2/H4/H5 PASS、H3 FAIL**，
  连 H3 的错法都一样（`A1: NONE`）⇒ **两臂都过**，`planner` 本轮不动。速度侧一并量到：FA 在 235.9k
  预填 **1.94×**、生成 **7.6×**（1.7 → 12.9 t/s）；q8_0 预填不变、生成 **0.63×**，买内存不买速度。
  顺带更正：L6 的「f16 基线」是 FA 生效的口径（生成 12.9 对 1.7 t/s），速度数不能跨两份 build 混用。
  「容量翻倍」仍未成立，要另跑 fit 实测。[ADR-0026](docs/decisions/0026-q-line-quality.md)，证据 `e3/q-line/`。

- **S4 跨机快车道 / 512K / 槽池尺寸（2026-12-07）**：长预填期间的短请求同机 **43.3 s**、跨机 **0.060 s**；
  512K 用 `-fa on` **起得来**（GTT 81.65 GB，id 与 256K 不同，仍要 `--allow-output-change`）；
  双机各 58,928 token 预填并行 330 / 318 t/s、墙钟 **187.7 s 对单机 182.0 s = 1.03×**；
  **槽池要按请求大小配**——58,928 token 的预填在池子 262,144 时把两台都弄死，`-c 65536` 通过，
  planner 档位改为 4×64K / 4×128K / 2×256K / 1×512K。235K 双机三次没跑完，交付的是 59K（判据降级）。
  [ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md)，证据 `e3/s-line/s4/`。

- **S3 多槽与 256K/512K（2026-12-07）：2 槽 ×256K 可用，512K 起不来。** 一台机一个 2 槽后端
  （`-np 2 --kv-unified-per-slot 262144`）2 条并发完成、GTT 峰值 95.27 GB；4 槽 ×128K 也起得来。
  并发速度：`np=2` 每流 decode 是单槽的 **0.77×**、合计 **1.064×**（`np=4` 每流 0.3–0.6×）——
  **多槽买容量不买吞吐**。512K 在 RoPE 之后被内核 **OOM kill**；ngram 自投机 0.92×（id 相同）；
  **同机空槽不是隔离**（长预填期间短请求 43.3 s），所以快车道改成跨机。router 改按槽记账
  （`SlotPool` + `id_slot` 透传 + 前缀亲和，实测 `prompt_n 2175 → 11`），planner 显式拒绝 512K 并带实测理由。
  [ADR-0024](docs/decisions/0024-serving-slots-and-256k.md)，证据 `e3/s-line/s3/`。

- **S2 配置扫描（2026-12-07）：批 / 装载模式 / FA 各值多少——NOT MET。** 同一模型只改旋钮，在 7,300 与
  117,914 token 上各扫一遍：`-b 512` 对 `-b 2048` 是 −1.4% / +1.5%，**批不是杠杆**（P3 与 L4 的差距是模型不同）；
  `-ub 2048` 与 `-lm none` 在 128k 都**abort（ROCm OOM）**，这两条进了 `engine/serve/planner.py` 当拒绝规则；
  `-fa on` 在 128k 是 **1.579×**（198.2 → 313.0 t/s，CLI 复核），但生成 id 从第 **9** 个 token 起分叉（8k 第 10 个），
  ⇒ 只当"吞吐优先"的显式选项。新增 `engine/cli/plan_run.py` 与 10 条单测。
  [ADR-0023](docs/decisions/0023-s2-config-sweep.md)，证据 `e3/s-line/s2/`。

- **S1 服务形态落地（2026-12-07）：双副本路由 1.995×，同文档重问的 prefill 1/46。** 引擎第一次有组件进入真实
  执行路径：新增 `engine/serve/`（router + 文档级 KV 盘缓存）与 `engine/cli/serve.py`，12 条单元测试。
  host-a/host-b 各一个 `llama-server -np 1`：8 个请求 × 256 token 并发，聚合 **140.066 vs 70.195 t/s = 1.995×**，
  两台各 1024 token；同文档第二次请求 `prompt_n` **3,635 → 8**、`prompt_ms` **1,250.5 → 27.1**（1/46），
  缓存路径与冷重算 **id 16/16 相同**；负载下 p50 **9.14 s** 对单机 **16.41 s**。缓存键含模型/构建/ctx/KV 类型
  版本戳，跨构建自动失效。**没测的一格**：长上下文双副本——两台只有 olMoE（`n_ctx_train` 4,096），
  IQ4_XS 只在 host-a。新增 [ADR-0022](docs/decisions/0022-serving-router-kvdisk.md)，证据 `e3/s-line/s1/`。

- **E5-1 动态均衡（2026-12-07）：用既有实测算完 break-even，不立项。** ADR-0012 把动态重排推到 E5，并留了触发条件
  （命中率低于 All-to-All 与驱逐成本的交叉点）——那是**比较**，不是新实验，所以直接用已入库的 E2/E3/E4 数算
  （`e3/p-line/e5/break_even.py`）：全动态 EP 每 token 要搬 **487.5 MB**（两轨 **70.2 ms**，是单机一步 4.975 ms 的
  **14.1×**、单轨 28.2×），而 E4-b 实测每 token 只搬 **39.5 KB**（两者差 **12,356×**）；两 rank 的本地命中份额
  **48.77 / 51.23**（可均衡余量 1.23 个百分点）对双机亏损 **+19.7%…+34.4%**；0.125 GiB 下命中率 **80.24% / 95.34%**
  ⇒ 触发条件不成立；容量侧 247.57 GiB 的权重放进 248 GiB 的双机只剩 0.43 GiB，而 262k 处 KV+compute 实测要 39.1 GiB。
  新增 [ADR-0021](docs/decisions/0021-e5-dynamic-balancing-break-even.md)；ROADMAP 的 E5 段与状态板一并改写，
  E4 段那句「247.57 GiB > 248 GiB」的不等式更正为「少 0.43 GiB，余量不够 KV+compute」（结论不变）。
  E5-2（更细 EP）与 E5-3（换后端）仍不立项：缺消费者与判据。
- **E1b output-identity 实测（2026-12-06）：换专家放置会改采样 token 序列——负结果。** 把 P1 的 KV 臂换成放置臂，
  复用 `llama-server` 的 `/completion` + `return_tokens`（本构建唯一的 ids 出口），ctx 4,096、同一份 3,625 token
  确定性 prompt、贪心 256 token，只换放置：`-ncmoe 8` 从第 **75** 个 token 起与 A0 分歧（**175/256** 个位置不同）、
  `-ncmoe 16` 从第 **44** 个（**197/256**），每个臂两腿逐 id 相同（可复现），`n_ids` 全 256。臂不是空操作：
  每 2 层 GTT −460 MB / host RSS +480 MB，与 P3 测过的旋钮系数一致（8 层 −1.93 GB / +1.91 GB，
  16 层 −3.88 / +3.81 GB）。为回答「放置本身」又补了同设备臂：fork 侧 3 行补丁让 `-ot` 能指到设备自己的
  host buffer（`ROCm_Host`），B8 与 `-ncmoe 8` 在 **buffer 账、graph splits（26/18）、ids、生成速率四项上完全相同**
  ⇒ 这个 build 里没有「权重在 host、计算仍在设备」的可达配置（CPU 峰值 110% → 1090%、图 2 → 26 段），
  落点与计算路径不可分。因此 E1a 的「3072 个专家单元 sha256 全等」**不能**升级成「输出逐 token 不变」；
  新增 [ADR-0020](docs/decisions/0020-e1b-output-identity.md)，ROADMAP 的 E1b 与状态板、engine/README 的缺口段一并改写。
  不声称：单模型、单构建、单 prompt、256 个贪心 token，只比 id 不比 logits。
- **补测（2026-12-05）：长上下文下并发换不到吞吐。** 32k 槽、128 token 贪心：np=1 单流 21.56 t/s、
  np=2 合计 19.51、np=8 合计 **19.64**（单流被压到 1.0–7.3）。4,096 槽下的 2.7× 只在短上下文成立，
  长上下文 decode 由 KV 带宽主导、8 条流各读各的。服务形态的结论：长上下文用 np=1。
- **更正（2026-12-05）：P3-B 的容量判断错了。** 上一版说 262k×np=8 需要 139 GB、装不下；实测是
  **38.94 GB**（8 × 32k 填满 257,416 token），余量三倍。两条错因：`-c` 是**按槽平分**的（`n_ctx_slot = c/np`），
  总 KV 恒为 `c × 30,976 B ≈ 8.1 GB`，与 np 无关；基线也不该用 llama-cli 的 73.7 GB（server 同配置只有 39.2 GB）。
  旋钮因此仍然不立项，但理由换了：不是不够大，是这一档不缺内存。附带纠正：并发**不提** prefill 聚合
  （np=1 1,676 t/s、np=8 1,740 t/s），代价是每槽上下文被切分。
- **P3-A / P3-B 入口实测（2026-12-05）：两条都 NOT MET。** A 线在 fork 里给小批 `MUL_MAT_ID` 加环境开关，
  强制走按专家分组的 MMQ（每专家只读一次）：`-np 8` 下中位 **422.38** 对基线 424.29 t/s（**−0.45%**），
  6 次生成文本 sha256 一致 ⇒ 这个形状上专家权重流量不是瓶颈，不写新内核。B 线撞到一个前提：这个构建的
  `llama-server` 把槽上下文截到 `n_ctx_train`（OLMoE = 4,096），`-c 262144` 无效；按 L 线 KV 30,976 B/token 估算
  262k×np=8 约需 139 GB（>128.8 GB），而 `-ncmoe 16` 只腾 3.84 GB ⇒ 旋钮不够大。副产品：`-np` 并行是真的，
  4,096 槽上下文下 np=8 聚合 **424 t/s** 对 np=1 的 155.7（2.7×）。
- P 线至此收口：P1 / P2 / P3 / P3-A / P3-B **五条都没有杠杆**，理由与数字都在 ADR-0019。
- **P3 实测（2026-12-04）：NOT MET。** `-ncmoe` 0..16 在 7,300 与 29,400 两个 prompt 长度上扫了 20 点，
  pp 与 tg **都单调下降**（7.3k：pp 4004.6→2993.3 t/s、tg 204.1→108.5 @16 层；29.4k：2079.2→1780.1、
  204.4→111.8），没有任何点超过 N=0，离 +20% 的判据很远。粗扫里 N=2 的 tg 凹陷（76 t/s）在 3 腿复测后
  是 183.8 ⇒ 噪声，不是峰。内存是搬家不是省：每 2 层 GTT 降 ≈460 MB、host RSS 等量上升，和值不变。
  判据因此落到 P3 行的"单调下降 ⇒ 要改派发顺序"那一档；预注册的仪器变更与不声称项记在 ADR-0019 里。
- P2 收口（2026-12-04，管理员签字）：**P2 关闭、预算转 P3**。去重率测得出（B=8：数字词 **78.44%**、散文 **55.76%**；
  用 `-ub 8` 的真 8-token ubatch 复核为 79.07% / 55.88%，与"连续 8 位"重建相差 0.03 / 0.01 个百分点），
  "去重率 <5% 就放弃"不触发；但**派发侧换不到字节**：按 HIP 源码，prefill 的 1,778-token 批走 MMQ、
  `mm_ids_helper` 已把 ids 排成按专家的紧凑张量（权重每个专家读一次），而 `ne2 ≤ 8` 的小批走 MMVQ 的 per-slot
  内核、本机 HIP 又把 `ggml_cuda_should_use_mmq_few` 编成返回 false 的空实现；本线跑的形状是 prefill 1,778 与
  解码 1，去重在这两种上都是零增量。判据与预注册见 ADR-0019 的 2026-12-04 追加节。
- **E2 的结论按有效数据重写**：q4_k_m 0.125 GiB 的字节命中率散文 **80.24%** / 数字词 **95.34%**（旧表 **0.85%**），
  0.25 GiB 95.13% / 95.49%；路由画像 top-1 **7.6%–12.5%**、90% 覆盖 **33–50/64**。"近均匀路由"撤掉；
  "专家缓存只值字节账目"改为"小预算就能抓住大部分访问"。ADR-0019 的 §Context 与 ROADMAP 的 E4 段也一并更正
  （E4 的判定本身靠容量算术，不受影响）。
- P3 开跑（2026-12-04）：`-ncmoe` 0..16 × 上下文 8,192/32,768 的扫曲线，预注册写进 ADR-0019 文末。
  起腿前先认下来的机制：`-ncmoe` 是 `params.tensor_buft_overrides` 的一项（`common/arg.cpp:2738`），
  在 UMA 机器上换的是"谁来算"，所以每点同时记 GTT 峰值与 host RSS 峰值，避免把"搬了个地方"写成"省了内存"。

- trace 语义闸门（2026-12-04）：**形状校验之外再加一道语义闸门**。新增 `engine/backend/trace.py` 的 `routing_sanity()`、`engine/cli/trace_check`（`--strict` 非 ok 退 1）、`engine/tests/test_e3_trace_sanity.py`（8 例），并在 `trace_stats` 判定非 ok 时打一行 WARN；`read_trace` 顺带支持 `.gz`。三项信号：块分区率（一个组是否覆盖全部专家）、零重复率对独立均匀期望的倍数（按组大小缩放，专家多时自动失去功效）、`distinct` 比对独立均匀的比值；有 `step` 字段时按 `step` 分组（真正的 ubatch），没有才退化成 `top_k` 连批。**起因是一个真缺陷**：`ggml_argsort_top_k()` 返回完整 argsort 的视图（`ne[0]=k`、`nb[1]` 仍是 `n_expert×4`），采集侧按连续字节回读，于是多 token ubatch 里每 8 行恰好是"某个 token 的整条 64 长 argsort"——块内不重复、全层计数 222/223。`olmoe-1b-7b-q4km.clean.jsonl.gz` 的 **prefill 段（26,671 行 = 58.2%）因此不是路由器的输出**；严格校验、三次逐字节一致、`build_hotness` 零未知层都放过了它。修复（逐行按 `t->nb[1]` 回读，fork 侧 keep-out-of-git）后在同一台机器、同一 prompt、同一 `-b 2048` 复采一次：`trace_check=ok`（块分区 0/3458、`distinct 比 0.339`），生成段 **1008/1008 行与旧件逐位相同** ⇒ 改的只是多 token 的回读。旧件标为 pre-fix、prefill 段不可用于任何路由统计；成因与缺口写在 ADR-0015 的 2026-12-04 追加节。
- 性能线 P2 入口实测（2026-12-04，有效复采）：同 ubatch 专家 id 去重率（`1 − Σdistinct/Σslots`，池化）在 **B=8 是 78.44%**（prefill **79.04%**、生成段 **62.57%**；B=2 35.61%、B=4 62.52%、B=16 87.74%；生成段随分块相位落在 60.68–62.68%），独立均匀路由的几何下限是 **34.4%**，所以预注册的"去重率 <5% 就放弃"**不触发**。口径：数字词 prompt 退化，路由高度集中（层 0 prefill 最热专家占 12.4%，均匀 1.56%）。换成英文散文 prompt 再采一条（同机、同参数，`trace_check=ok`）：B=8 去重率 **55.76%**（prefill 55.89%、生成段 51.38%），top-1 占 7.6%–12.1%、90% 覆盖 33–50/64 ⇒ **去重率不依赖那个退化 prompt**。"8 连批"这个口径还用真批核过：同 prompt 换成 `-ub 8`（prefill 变成 223 个真的 8-token ubatch），B=8 去重率 **55.88%**，与按连续 8 位重建的 55.89% 差 0.01 个百分点；数字词 prompt 上同样核过：真批 **79.07%** 对重建 **79.04%**。同一对复采里逐 token id 只有 70% 相同，说明批形状会翻动个别决策、但池化比率不动。**但派发侧没有增量**（按 HIP 源码核过）：大批（prefill 1,778 token）走 MMQ 的 mul-mat-id，`mm_ids_helper` 先把 ids 变成按专家排序的紧凑张量，权重每个不同专家读一次；小批（`ne2 ≤ 8`）走 `mul_mat_vec_q_moe`，按 (槽位, token) 逐对取专家、跨 token 重复不合并，而本机 HIP 把 `ggml_cuda_should_use_mmq_few` 编成返回 false 的空实现，所以 ≤8 的批拿不到分组路径。本线跑的形状是 prefill 1,778（已分组）与解码 1（没有重复），去重在这两种上换不到字节；1,778 token 的 ubatch 去重上限本来也是 `1 − 64/14,224 = 99.55%`，batch 8 要先有 8 路并行解码、并动 MMVQ 内核。因此建议按"测得出、换不到"关闭 P2、预算转 P3——属于判据改动，等 ADR-0019 追加节签字。顺带把 E2 的两条都降级："两个模型都近均匀路由"由缺陷行拉出，有效数据上不复现（散文 top-1 7.6%–12.1%、90% 覆盖 33–50/64）；命中率表在有效 trace 上重算后，q4_k_m 在 0.125 GiB 的字节命中率是散文 **80.24%**、数字词 **95.34%**（旧表 **0.85%**），所以"没有小热集、缓存只值字节账目"这句需要重写——留到 P2 收口那一节。

- 性能线 P1（KV 量化，2026-12-03）：`-ctk/-ctv` 的 q8_0/q4_0 **换不到速度**。262k 下 gen p50 对同上下文 f16 对照臂：**q8_0 0.667×、q4_0 0.934×**（判据 ≥1.4×）；GTT 峰值降 q8_0 **3.20 GB**、q4_0 **5.22 GB**（判据 ≥4 GB，只有 q4_0 过）；**逐 token id 也不一致**——`llama-server` 的 sampler id 上 q8_0 从第 43 个 token 起分歧（147/256 不同）、q4_0 的第一个采样就是 EOS，CLI 口径下三臂生成段在四个上下文都与 f16 不同（最早第 85 字节）；中短上下文没有收益（8k/32k 都在 0.97–1.00），越长的上下文 q8_0 越慢（128k −16%、262k −33%）。质量侧只测了 q4_0：262k 的 H1–H5 五档**全 PASS**（H1/H2/H5 与 f16 逐字节相同；H4 答案对、引用行号整体 +1；H3 两跳从 f16 的 FAIL 变 PASS——f16 + `-fa on` 的对照腿仍是 FAIL 且生成段与 `-fa off` 逐字节相同，翻转归因到 KV 量化，仍是单次观测）。按判据停在 P1，预算转 P2。判据与预注册在 `docs/decisions/0019-performance-line.md`，逐腿表与口径在 `engine/README.md` 的 KV 量化节。引擎侧：`kv.py`/`kv_budget.py` 现在按 K/V 各自的缓存类型做块量化记账（q8_0 34 B/32 元素、q4_0 18 B/32），8192 处与 loader 自报分配逐字节相同（251,658,240 / 133,693,440 / 70,778,880 B）。

- KV 放置模型（2026-12-03）：新增 `engine/core/placement/kv.py`（按层算 KV：全注意力层数、indexer 的 K-only 缓存、上下文固定的循环状态）与 `engine/cli/kv_budget.py`（上下文扫描 → 字节与"装不装得下"）。动机是标量公式在混合注意力模型上会错 **3.2 倍**：同一份 GGUF 元数据，`n_layer × 2 × n_head_kv × head_dim × dtype` 给 **96.00 KiB/token**，按层给 **30.00 KiB/token**，实测 **30.25 KiB/token**（`-c 16384` 与 `-c 32768` 的 GTT 峰值差 ÷ 16384，与按层预测差 0.83%）。
- L 线单机长上下文实测（2026-12-03）：声明上下文 **262,144** 同时是单机可达上限（9 个测点全 `rc=0`、无 OOM；GTT 峰值 73,736,691,712 B，余 **51.3 GiB**）；生成 p50 **24.269 / 22.539 / 20.574 / 16.952 t/s** @ 8k/32k/64k/128k；同 prompt 两次生成段**逐字节相同**；合成 haystack 易档检索 **24/24**，加难五档（单针/近失配/两跳/计数/位置）**4 PASS / 1 FAIL**——**两跳失手，答 `NONE`**，即 262k 检索不是无损，破点在间接引用而非距离；`-nkvo` 省 7.50 GiB GTT 但生成慢 **5.8×**（13.093 → 2.255 t/s），输出不变。口径与未声称项见 `engine/README.md` 的 KV 节。
- 状态板（2026-12-03）：修掉过期的 E4 行——E4-a（PR #16）与 E4-b（PR #17）**已合并**，`merge_bytes` 20,709,376 → **10,100,736 / 10,608,640 B**、p50 **7.193 → 6.687 ms/token**、设备 4314.3 → **2454.3 MiB**；"本地优先路由"的前提（近均匀路由）不成立，容量算术也排除双机（265.8 GB 对单机 124 GiB、双机合计 248 GiB）。新增 L 线阶段与其判据。
- `docs/setup/` 并入 `docs/npu/`：bring-up 文档现在在 `docs/npu/npu-bringup.md`，`docs/setup/` 目录删除
  （原 `setup/` 只剩这一个文件，单独成目录没有意义）。
- 收束（2026-12-01）：E3（TP=2 跨机）按判据**停止速度线**——八个独立二进制、最好一次仍比单机慢 **+19.72%**（p50 5.956 对 4.975 ms/token）；逐次调用仪器把差距拆开后，集合算子**内部**只占 **11%**（+8.8 µs/层），其余 **72 µs/层在回调之外，未定位**。双机的价值因此改写为**容量**：专家分片每 rank 持 **53.692%**（2,261,379,072 B）、设备 **2,439.2 MiB**，对单机 **4,299.2 MiB**。本轮只改文档与状态板，不跑新实验、不重跑性能线。
- 可见性：按管理员指令于 2026-11-29 恢复 **public**；变更前跑过标识扫描（工作树 106 文件 + 全历史 312 blob / 117 提交 / 提交信息，均 0 命中）与旧对象残留探测（`ba68a44`、`320e462`、`1f4c81b` 全部 422）。同日启用 ruleset `protect-master`：必须 PR、批准数 0、只允许 squash、禁强推、禁删分支、线性历史，`bypass_actors` 为空——**`master` 直推自此关闭**。
- 收束（2026-12-01）：E3-min 记为 **COMPLETE**；E1b/E2 的 **"measured" 半边记为完成**，E1b 的"输出逐 token 不变"**明确记为未验**（本库没有前向路径，证据只到专家 slab 字节级）。E3（TP=2 跨机）的结果在 `feat/roce-transport` 分支上，按判据**停止速度线**——八个独立二进制、最好仍慢 **+19.72%**，集合算子内部只占差距 **11%**，其余 **72 µs/层在回调之外、未定位**；双机的价值改写为**容量**（专家分片每 rank 持 53.692%、设备 2,439.2 MiB，对单机 4,299.2 MiB）。本轮只改文档与状态板，不跑新实验、不重跑性能线。
- 可见性：按管理员指令 `PATCH private`（2026-11-13），strix-hybrid 由 public 转为 **private**；外部主页/raw/codeload 实测 404、匿名 clone 401，owner refs 与 tags 完好。对外发布纪律不变，恢复 public 需另一次显式指令。

- 新增 `tools/build/`（`toolchain.mk`、`lib-hash.sh`、`lib-check.sh`）与 `docs/build.md`：把 HIP 构建的
  `--gcc-install-dir` 钉住。原因是 395-B 同时装了 gcc-15 与 gcc-16 两套头，clang 抓到 `c++/16`，
  两端 `libggml-hip` 因此差 248 B（全在宿主 `.text`/`.eh_frame`/`.got.plt`，GPU fatbin 段相同 `0ff7160f`），
  第十二轮之前的所有双机数字都跑在"不等价的一对库"上。新增 `make lib-hash` 与
  `make lib-check A_HOST=… B_HOST=…`（不等即非 0 退出），并规定"跨机 GPU 结论的前提是 lib-check 通过"。
- 移除 `tools/roce/rpc-multirail/`（215 KB）：RPC 多 rail 补丁集（1,601 行 `transport.cpp` 副本、1,405 行 diff、
  三次块日志、四个 applier）已被自研 runner（`tools/runner/`）取代，本库不再以 RPC 为路线。
  本文里描述该补丁集的历史条目保留为记录，但其中路径已在本次删除。
- E4-a（专家并行第一版，2026-12-01）：新增 `--ep 1` 与 `ggml_comm_ep_merge`。两端仍按完整槽位形状
  `[n_embd, n_expert_used, n_tokens]` 跑专家 GEMM（远端槽用重映射占位），在专家输出之后、epilogue 之前与对端
  **交换整块并按槽位专家归属挑选**——本地槽留自己的、远端槽取对端的，不做任何浮点运算，所以加权与槽位求和的
  顺序与单机完全相同。两机 olMoE 实测：`--logits-out` 与单机参考 `cmp` **无差异**（ids 亦相同），
  `EP mode=1 merge_calls=256 merge_bytes=20709376 ndiff=0`，本地命中率 0.4877 / 0.5123（两端 own 之和 = 槽总数 2528），
  设备占用 4314.3 → **2454.3 MiB**。负向对照：EP 客户端无服务端时 rc=1、不写 ids。本版只省显存不省算力
  （远端槽仍占位计算），p50 4.976 → 7.193 ms/token 是通信代价，不是回退。
- `tools/roce`：新增 `alltoallv_bytes`（按**字节**计数的变长 all-to-all）。原有 `alltoallv_i64` 的 counts 以
  int64 元素为单位，搬 f32 载荷要么丢尾字节要么被迫补齐；新函数照抄其语义只去掉那处缩放，ctrl 面的一致性校验保留。
  395-B 实测三种配置（8 的倍数 64/16、奇数 37/5、零长 0/37）对端 `memcmp` 全等，ASan/UBSan 干净。
- E4-b（2026-12-01）：EP 的 merge 改为**只发自己拥有的槽**。所有权把槽分成互斥两半，本端发送的就是对端缺的，
  两端按同一枚举顺序（t 外层、s 内层）打包，因此不需要交换索引；分块按真实剩余长度发，不再把 32 KiB 的半块
  补成 64 KiB 整窗（第一版补了，`pad_bytes` 把它暴露出来）。每层省掉一次 8 字节 AllReduce——长度为
  `n_own*elem` 与 `(total-n_own)*elem`，两端一旦对归属判断不一致，`alltoallv_bytes` 的控制面校验直接失败，
  比原来的计数校验更强。两机 olMoE：`merge_bytes` 20,709,376 → **10.10 / 10.61 MB**（两端之和等于旧总量），
  `pad_bytes=0`，p50 7.193 → **6.687 ms/token**，ids 与 logits 在既有判据腿（5 token prompt + 16 步解码）
  上仍**逐字节相同**。新增 `--ep-no-comm` 时延对照：该腿 p50 5.162、节点内 p50 4 µs，说明差额主要在线
  （约 1.5 ms/步）而不是自定义节点的岛开销（约 0.19 ms/步）。
- E4-b 的**已知边界**：把 prompt 拉长测到 320 token 时，EP 与单机的 logits 出现系统性小差异（4 行全部不同、
  均值 0.07、最大 1.02），而两端各自跑两次完全一致，所以不是噪声；≤160 token 与解码步仍逐字节相同。
  目前只有现象与分界，没有定位到原因（怀疑与批大小改变后图切分/算子选择有关），未修。
- 记录边界整改（按 agent-ready-repo-spec 3.3.0 的 `documents/environment-independent`，tag v3.3.0 已发布）：
  把只对本机成立的内容移出库。
  - `docs/setup/395-b-npu.md`（机器名 + 本机源码布局 + 本机 Python 路径）改写为与机器无关的
    `docs/setup/npu-bringup.md`：保留两处可复现的坑（IOMMU 默认关、memlock 8 MB 导致 XRT mmap 失败），
    写成「前提 + 事实 + 怎么验证」，路径换成 `<mlir-aie-src>` / `<xrt-src>` / `<venv>`；机器细节进本地日志。
  - `.tasks/TASK-001.md`（状态卡 + 本机证据路径）移出库：状态与证据进本地日志，契约字段（`done_when`）
    不再以文件形式留在库里（按 guide/06 §3.4 不建独立状态文件）。
  - `engine/README.md` 的模型目录、`docs/npu/xclbin-build.md` 的缓存与源码路径、`docs/LESSONS.md` 的
    「本机路径」、`SECURITY.md` 的「本机工具链」改成与环境无关的写法；`ROADMAP.md` 与 `xclbin-build.md`
    里的规则 slug 由 `documents/machine-independent` 更正为 `documents/environment-independent`。
  - 保留并说明：`CHANGELOG` 的历史条目、`ARCHIVE.md` 的归档指针、ADR-0015/0016/0018 的实验前提路径
    （前者为已发布记录，后两者是"两端同一路径"这一实测前提的一部分）；`AGENTS.md` §5 与
    `.github/ISSUE_TEMPLATE/bug.yml` 的占位命名空间是规则本身，不是环境现场。
- docs(adoption): 采用记录重签到 specVersion 3.3.1（`governance/commit-identity` 与 `documents/environment-independent` 两条新增 `should` 均已满足；判据无收紧，档位维持 L2；复审日期改到 2026-03-02）。
- docs(adoption): 修正符合性声明——未满足的 `should` 与前提不成立的「不适用」项分开表述（`governance/owner` 补入未满足清单；`R061`/`R024`/`R026` 移入「不适用」节）。
- docs(adoption): 采用记录重签到 specVersion 3.3.2（判据零变化）。
- docs(adoption): 采用记录重签到 specVersion 5.0.0；按 5.0.0 的判据句重核——PR 模板补「影响面」节、CHANGELOG 版本节补升号依据句，未满足仍为三处（R005 / R060 必需检查 / R044），ruleset 回读把批准数由过期的 0 更正为 1。
### 新增
- **两端 `libggml-hip` 统一成同一个文件，而干净树的补丁入口坏了十四轮（round 50，新代码 `apply_tp.py` v11 入口修复 + 构建脚本）**：从 round 32 起每个 GPU 数字都挂着同一句caveat——两端各自从同一份源码编 `libggml-hip.so.1.0.0` 却拿到不同的字节；round 32/34 用目标文件（150 个里 148 个逐字节相同）、ELF 段（31 段里 11 段相同，含 `.hip_fatbin`）、`.comment`（逐字符相同）与后端认领表判定「一份实现、两次编译」，附录 31 把它结在段级。那是判断不是同一性：那些树是补丁叠出来的，两端各自做过 `git archive`，round 32 之后没有任何一轮证明过**输入**逐字节相同。本轮改成用构造消掉它。**三个发现，只有一个是答案。** ① **编译器解析的 C++ 头不同，修法是一个开关**：用工具链自己的驱动直接量（不是从目标文件反推）——`hipcc -E -x c++ -v /dev/null` 在 A 解析 `/usr/include/c++/15`、**B 解析 `c++/16`**（B 装着 15 和 16 两套 GCC），于是同一个 `.cu`、同一个绝对路径、逐字节相同的命令行，两端 include 了**不同的 libstdc++**；加 `-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15` 后两端都解析 `c++/15`。这是「工具链不同」那一类，**不是**增量残留、不是 CMake 缓存、不是构建时刻、不是路径嵌入、不是编译单元顺序——后四类被构造排掉（新树、新构建目录、`SOURCE_DATE_EPOCH=1764547200`、两端同一绝对路径 `~/src/e3-eq`、同一 `-j32`）。② **TP applier 的「从干净树打」入口从 v11（round 36）起就是坏的，坏了十四轮**：在原始树上重放链会中止于 `llama-graph.cpp: v11 tp_pre anchor matched 0 times`——v11 改写的是**无守卫**那句 `const bool tp_pre = g_tp_shard.axis == 2;`，而 `V8_MOE` 早就直接写带守卫的那句（v8 写在 v11 之后），此后没人从头跑过整条链；round 33–49 每轮都是「在已打补丁的树上再打一个」，只走这条路。修法是 `patch_v11_gc` 里一个 marker：锚点不在但 v8 那句在时，把那一行规范成 v11 本该写的 `// E3 R36 tp_pre`（也正是 v18 的锚点），**图里的语句一行没动**。③ **两端 `~/e3/patch` 的 MOE_TRACE 基础头是旧的**：11:50 那份早于 round 23 的 `step` 键，于是干净树构建死在 `llama-graph.cpp:308: 'ubatch_seq' is not a member of 'llama_moe_trace'`（v14 的 dump 要用部署树那个头里的计数器）；把工作区那份（`2b6a488e`，即部署树据以构建的那份）推到两端后，新打出来的头是 **`393e11aa`＝部署树自己的头哈希**。**输入与结果**：一个 tarball（A 上 `git archive HEAD`，`79c69f4b`，`ea71b345…`、38,864,570 B，经 rail0 送到 B，**解包前 B 上校验 sha256**）；一个绝对路径 `~/src/e3-eq`；同一个 applier（`67cfb5c4`）打 `apply_moe_trace.py`+`apply_tp.py`（v6..v25 从零），`TPPATCH_RC=0`，**六个被打补丁的源文件两端逐字节相同**；同一条 cmake 命令行（逐字记进构建日志）、`LC_ALL=C LANG=C TZ=UTC`、两端 clang 24.0.0 / gcc 15 / `libstdc++ 5bb0d213` / `libamdhip64 3eb7b537` / cmake 4.2.3 / binutils 2.46、两端 `BUILD_RC=0` errors 0 warnings 13（123 s / 122 s）。**全库哈希表：五个库全部相同、150 个目标文件全部相同**——`libggml-hip` 两端都是 **`7d3242a150366052`、83,676,552 B**（round 32–49 是 A `85b76cd2` 83,676,544 / B `14f26248` 83,676,296）；`libllama 65e848f7`（6,093,104）、`libggml 47cd9d9d`（59,552）、`libggml-base 7e168925`（1,002,776）、`libggml-cpu 49d00932`（1,707,856）同样逐字节相同，`LIB_SAME=5 LIB_DIFF=0`、`OBJ_SAME=150 OBJ_DIFF=0 OBJ_ONE_SIDED=0`；两部可执行文件也各是一个文件（`runner50 a83e467d`、177,120 B，`comm_pair50 51674325`、171,736 B，同一条 `g++ -std=c++17 -O2 -march=native` 命令行、0 warning）。统一后的文件**不是任何一端的旧文件**（比 A 旧的 +8 B、比 B 旧的 +256 B）——它是这棵树第一次让 `.rodata`/`.text` 的死块差异和 `std::` 算法实例化都来自同一套头。为此准备好的退路（`readelf -S` 段表、`objcopy` 逐段 sha256、`.comment`、`strings` 找嵌入路径）**没有用上：没有东西可 diff**，这是那条退路的诚实状态：写了、部署了、没触发。**然后是 GPU 自证，因为逐字节相同的库不等于同一个计算**：`runner50 a83e467d`（177,120 B）两端都对着新树编，两端都通过二进制自己的 RUNPATH 解析到 `libggml-hip 7d3242a1`（`ldd` 与 `readelf -d` 互证）；每台 3 腿（贪心——runner 没有采样参数）、`--ngl 99`、16 线程、runner 自带 5 token prompt，`-n 8` 两条 + 为与 round 32 起所有轮次对齐的 `-n 16` 一条。**机内**：两条 `-n 8` 腿的 ids 与 logits 逐字节相同（`SELF_IDS_AGREE=1`、`SELF_LOGITS_BITWISE=1`）——自己都复现不了的机器不能与别人比。**跨机 `-n 8`**：ids `7785,15,187,187,510,5347,273,253`、ids 文件 sha `e6f218c7`、logits 文件 sha `ba12c9e4`（1,609,728 B）**两端相同**；量出来的不是断言的：`n=402432` 个 float、`ndiff=0`、`max_abs=0.000000e+00`、scale 18.686060、**`rel_max=0.000000e+00`**（阈值 1e-6）、逐元素比 `0.000000e+00`、`bytes_equal=1`。**跨机 `-n 16`**：ids fnv `48ed5e045be53d2f`、text fnv `db7f535faf5883ab`、logits sha `c957eca747f7c90d`（3,219,456 B）同样两端相同，`n=804864`、`ndiff=0`、scale 21.122356、`rel_max=0.000000e+00`。**连续性**：`48ed5e045be53d2f` 是 round 32 以来每轮都打的 ids 参考，`c957eca747f7c90d` 是 round 40 记下的单机参考 logits 哈希 ⇒ 统一后的构建算出的**与那些轮次量的二进制是同一组数**，操作判据比要求的更强：不是「≤1e-6」而是「同样字节」，每台两次、跨机、两个生成长度。**这对以前的 GPU 数字意味着什么**：旧的那一对在数值上也是相同的（round 32 用同一 runner 各配本机库跑出同一 ids 与同一 logits 哈希），所以**没有哪个已发数字因此作废**；变的是可用的说法——「两次构建在一次运行里一致」变成「两次构建就是同一个文件」。实际差距在样本量与尾部：舍入常数差一个 ulp 在 ids 上根本看不出来，248 B 的代码差也不是腿矩阵能界定的东西；这个缺口现在从源头关掉了。**明确没做**：① 这是把开关**钉住**，不是改机器——B 上仍装着 `c++/16`，任何漏掉该参数的构建会静默拿另一套头，所以钉子放在构建脚本里，手跑 `cmake` 仍会踩；两端装同一版 GCC 才是耐久做法，本轮没做。② **部署树没重建**：`~/src/tp-r32` 仍是 A `85b76cd2`/B `14f26248`，两台现役库未变，把 `e3-eq` 的构建推广上去是另一件事、另需一张腿矩阵。③ 新树与部署树**代码相同、源码不同**：`llama-graph.cpp` 出 `f2d27d7f` 对部署的 `a1d78d34`，差别**全在注释**（round 38–49 在部署树上改过注释位置，从零链不带这些编辑），代码行一条不差——写下来是因为将来按树哈希比对的人会看到它，不该读成一次改动。④ 证明范围：一个模型（olMoE q4_k_m）、一个 prompt（runner 自带 5 token）、一对机器、`-n 8` 与 `-n 16`、`--ngl 99`；混合 `ngl` 梯、TP 腿与速度线都没重跑（本轮目标排除速度线，且那些 TP 数字不依赖跑的是两份库里哪一份，因为那对库的数值等价早已用同一 ids/logits 显示过）。ADR-0018 附录 47、`e3/state/r50-libs-fold.txt`、`r50-gpu-{A,B}.txt`、`r50-build-{A,B}.txt`、`r50-tree-{A,B}.txt`、`r50-tar-ship.txt`。
- **集合算子里的钱被量出来了，而且只占残差的九分之一（round 49，新代码 `apply_tp.py` v25 + runner 侧两处）**：附录 45 停在一句没测的话上——「同一笔字节里装了对方的进度」。本轮直接问传输层，**每次调用**：`roce::allreduce` 补上 allgather 早就有的 `ExchPhases*`，两个 comm 回调在 `TP_CALL_LOG=<path>` 打开时逐行写 `step seq tag bytes us post_us wait1_us wait2_us move_us first entry_us`，报告加 `TP_CALL_SUM calls=… first_send=… first_recv=… post_us_mean=… wait1_us_mean=… wait2_us_mean=… move_us_mean=…`（`first=s` = 本地 SEND 先完成，`first=r` = 对端报文先到）。**预测被写成可证伪的**：`sentinel` 与 `nff` 同 8192 B、同 288 次调用，所以填缓冲和拷出必须不动——它们确实不动（Δ −0.00 / +0.00 µs）；`+26.78 µs/次` 的差里 `+27.75` 全在两个完成等待上，其中 **+22.17（83%）是对端报文到得晚**，自己 SEND 完成只贵 +4.66。**然后是本轮对上一轮的更正**：干净腿上 `TP_BUDGET coll_us_per_graph` 中位 `sentinel` 665.2 对 `nff` 524.8，差 **+140.4 µs/token = 8.8 µs/层**，而 p50 差是 **+1.299 ms/token = 81.19 µs/层** ⇒ 附录 45 记在「GEMM 等它」名下的 70–75 µs/层 里，**只有约 11% 真在集合算子内部**，其余 **72 µs/层 在回调之外**，这只仪器看不到谁在等。方向（对端到达那一半占主导）成立，量级不成立。**v25 另把岛律变成闸门**：`TP_SPLITS` 行现在自带 `law=`（`n_splits == 2 + 2×cust`），违反时另打 `TP_SPLITS_LAW_VIOLATION`；5 条插桩腿（`ref` 937/0/2、`nff` 953/16/34、`sentinel`/`ids` 969/32/66、`both` 1033/48/98）共 18–36 行全 `law=1`、0 条违例行，`LAW_GATE=5/5`。**20 腿、5 臂、一对二进制**（干净腿 3 条/臂，`-call`/`-split` 只做记录不进中位）：p50 中位 `ref` **4.975** [4.967..4.979]、`sentinel` **5.956** [5.873..5.959]、`both` **6.373**、`nff` **4.657**、故意错的 `ids` 5.911；账目 `sentinel−ref` **+61.31 µs/层**、`both−ref` **+87.38**、`both−sentinel` **+26.06**、`nff−ref` **−19.87**、`nff−sentinel` **−81.19**。**判决**：最好正确臂 **+19.72%**（第八个二进制：21.64/20.98/22.13/20.07/19.74/19.96/20.14 之后）⇒ `V14_VERDICT=STOP_SPEED_LINE` 维持，持平还差 **−45.77 µs/层**；**双机的价值照本轮账本改写为容量**：`both`/`nff` 各持 2,261,379,072 B = **53.692%**、设备 **2,439.2 MiB**、VmRSS 413,340–414,924 kB；哨兵族 **55.140%**/2,497.2 MiB；单机 100.000%/4,299.2 MiB ⇒ 约 7.3 GB 对 4.3 GB，**不是更快，是装得下更大的模型**，默认轴选 `nff`。**两个记录错误照写**：① 闸门给客户端导出的 `TP_CALL_LOG` 用了主机名（`$OUT-$H.calls`）而 `CALL_GATE` 找 `$OUT-cli.calls`，冒烟腿因此读成 `cli_rows=0/288`；② 第一版在 `$OUT` 定义之前就 `export`，冒烟腿死在 `OUT: unbound variable`、连模型都没加载。**统计诚实**：每臂 3 腿时精确置换检验的地板是 **p=0.10（20 次重标号里 2 次）**，本轮所有对比都读到 0.1000，那是地板不是结果。**身份**：`runner 449db25e`（177,120 B，**变了**——`comm_op.*` 与 `tools/roce/ops.*` 编进去；`runner.cpp ac11df6c` 未变）、`libllama abdcd189`（6,093,104 B）两端相同、`llama-context.cpp 87491f95`（+586 B）、graph `a1d78d34`/loader `0561fab9`/`llama.h b94f5023` 未变、hip A `85b76cd2`/B `14f26248`、cpu `bcabc6d9` 构建前后不变，两端 `BUILD_RC=0` 0 error 0 warning；闸门 `LEDGER` 20/20、`MASK` 20/20、`MOE` 16/16、`SENTINEL` 4/4、`SPLITS` 5/5、`LAW` 5/5、`CALL` 4/4、`ARM` 15/15，ids 正确腿全 `48ed5e045be53d2f`（故意错 4 腿 `01b9441f457b407a`）、0 非零 rc、0 error 行。ADR-0018 附录 46、`e3/artifacts/r49-gates.md`、`e3/state/r49-timing.txt`。
- **每多一个 custom op 就多两个图岛，而 66 µs/层 的残差在集合算子的位置上（round 48，新代码 `apply_tp.py` v24）**：round 39–47 全靠「改图」按减法定价，`sentinel − ref` 那 66 µs/层 从没被正面量过。本轮不改答案，只加一个探针和一条故意错的臂。**`TP_SPLIT_PROBE=1`** 在 `llama_context::graph_compute()` 打 `TP_SPLITS step=… nodes=… cust=… n_splits=… n_backends=…`：`cust` 数 custom op 节点、`n_splits` 取 `ggml_backend_sched_get_n_splits()`（round 47 一直缺的逐图 split 表，原来这个 API 本树就有）。**岛律 `n_splits = 2 + 2×cust`** 在每条插桩腿的每一行都成立：`ref` 0→**2**、`sgraph`/`nff`/`negcomm` 16→**34**、`sentinel` 32→**66**、`both` 48→**98**。两个读数：**岛不是价**——`sgraph` 把岛砍一半（66→34）只买到 **+3.44 µs/层（p=0.4667）**；**价在位置**——`moeshard`+`sentinel` 加 `--tp-no-comm`（故意错，ids `2813e27beca83e6a`）是 **4.824** 对 `sentinel` **6.029**，差 **+75.28 µs/层（p=0.0048）**，而 `nff` 与 `sentinel` **通信完全相同**（`calls=288 bytes=2,850,816`）却差 **−85.47 µs/层（p=0.0022）**：n_ff 轴两边对称、调用本身 356–493 µs/token，专家轴必须等对端 ids/隐状态到齐才能算远程专家，同一笔字节里装了对方的进度（610–814 µs/token）⇒ 附录 39 那个「GEMM 等它」值 70–75 µs/层，被点名的重映射 op 只值 +3.44。p50：`ref` **4.972**、`both` **6.349**、`sentinel` **6.029**、`sgraph` **5.973**、**`nff` 4.661**、`negcomm` 4.824。**判决**：`moeshard` 最好正确臂 **+20.14%**（第七个二进制）⇒ `V14_VERDICT=STOP_SPEED_LINE` 维持，持平还差 −47.06 µs/层；`nff` **−6.26%（p=0.0357，p99 +0.213 ms）** 是容量默认档该选的轴，但**不重开 `moeshard` 的速度线**。**三条记录错误照写**：`nff` 被当 mask 值传、跑成 `both` 5 腿（闸门 `want=nff got=both`）；`SPLITS_GATE` 误把 `nff`/`sgraph` 当无 host 节点（两者保留集合算子，那就是 custom op）；`nff` 腿带着专家轴的 `EXPECT_LOAD=0`。**身份**：`runner 7bcee8fc` 未变、`libllama 34089c3a` 两端相同、`llama-context.cpp 05512b8b`（+909 B）、graph/loader/llama.h 与 `libggml-hip`/`-cpu` 未动，两端 `BUILD_RC=0` 0 error 0 warning。ADR-0018 附录 45、`e3/artifacts/r48-gates.md`、`e3/state/r48-timing.txt`。
- **掩码的价是它「回程」的那一次 cast，不是权重上的乘法——round 46 那个名字被实测推翻（round 47，新代码 `apply_tp.py` v22+v23）**：附录 43 留下一句没测的机制——「掩码 op 的价不是它过界，而是它改写 GEMM 直接消费的那张 weights 张量」。本轮把它做成两条臂。**`nomul`（v22）**＝哨兵答案（外来 id 指向装载器那个全零专家，所以权重不需要掩码就是对的）**加上** `both` 建的那个掩码节点：同一份 ids、同一函数体、同样的 `cast`/`reshape`，进图但**没人读**；与 `both` 的唯一差别是不乘进 `weights`。**`nomulraw`（v23）**＝同一个节点**去掉 cast 和 reshape**，也就是 round 45 定价过的那副几何（没人读的 op ≤3.06 µs/层）；它的存在是因为第一遍矩阵把钱放在「节点」而不是「乘法」上，而那个节点与 `xop` 的差别正是 cast。臂行现在带 `mul=`（`both` 1、`sentinel`/`nomul`/`nomulraw` 0），死节点自己打一行 `TP_MASK_NOMUL ran=1`——「节点跑了但没人读」是读回来的，不是假设的；两条臂答案都正确，且与 `sentinel` **逐位相同**（18/18 腿），这就是「死节点不改变任何结果」的结构证据。**30 腿、6 臂、一对二进制**（`ref` 3、`both`/`sentinel`/`nomul`/`nomulraw` 各 6、故意错的 `ids` 3；无插桩腿进中位）：p50 中位 `ref` **4.971**、`both` **6.353**、`sentinel` **5.963**、`nomul` **6.256**、`nomulraw` **6.062**、`ids` 6.001（故意错）。**拆分（精确置换，n=6/6）**：`both−nomul` **+6.03 µs/层（p=0.2316，不可分）**＝权重上的乘法；`nomul−nomulraw` **+12.09（p=0.0022，可分）**＝那次 cast 和 reshape；`nomulraw−sentinel` **+6.22（p=0.5606，不可分）**＝裸的 host 节点；`sentinel−both` **−24.34（p=0.0022）**。同一晚先在 v22 上量过一遍（24 腿）给的是乘法 +2.81、节点 +22.84——两份矩阵都把乘法留在噪声里、把节点放在 18–23，所以 **−24.34 里不是那个乘法**：唯一单独可分的是 `cast`（+12.09），也就是「让掩码张量回到加速器」的那一步；裸节点是免费的（+6.22，n.s.，正是 round 45 的 ≤3.06），而乘法消费的是一张已经回到设备的张量，所以在它之上加不了多少。三项相加正好闭合这条账：6.03+12.09+6.22=24.34。**判决不变，这是第六个二进制量同一条线**：最好正确臂 `sentinel` 5.963 对 `ref` 4.971 = **+19.96%**（+21.64/+20.98/+22.13/+20.07/+19.74 之后），要持平还得再 **−46.47 µs/层**，而本轮说明那不是「再拿掉一个节点」而是一整块 op+形状的开销 ⇒ `V14_VERDICT=STOP_SPEED_LINE`。容量句照旧且逐 rank 有数：掩码臂各持 2,322,327,552 B＝**55.140%**、设备 2,497.2 MiB、VmRSS 413.1–413.6 MB；`both`/`ids` 53.692%、2,439.2 MiB；单机 100.000%、4,299.2 MiB ⇒ 约 7.3 GB/rank、单机的 1.7 倍：**双机不是更快，是更大**。**闸门**：`LEDGER_GATE` 30/30、`MASK_GATE` 30/30（`mul=` 逐臂读回）、`MOE_GATE` 27/27、`SENTINEL_GATE` 12/12（`forced_by` 是本臂 env）、**`NOMUL_GATE` 12/12**（`mode=nomul|nomulraw ops=2 mul=0 gops=0 xops=0` 且节点体 `ran=1`）、`RANKS_AGREE`/`RANK_LOGITS_BITWISE` 27/27、ids 27 条正确腿全 `48ed5e045be53d2f`（3 条故意错 `01b9441f457b407a`）、30 腿 rc 全 0、0 error 行、`LOGITS_VS_SENTINEL` 在 `both`+`nomul`+`nomulraw` **18/18 逐位相同**。**身份**：`runner 7bcee8fc`（172,888 B）**与 round 46 逐字节相同**——本轮没碰 runner 源码，重编仍是同一二进制；`libllama 7060369f`（6,092,952 B）两端相同、`llama-graph.cpp a1d78d34`（比 v21 +3,848 B）、`llama-model-loader.cpp 0561fab9` 与 `include/llama.h b94f5023` **未变**、`libggml-hip`/`libggml-cpu` 两端构建前后各自不变（A `85b76cd2`/B `14f26248`、`bcabc6d9`），两端 `BUILD_RC=0` errors 0 warnings 0；本地 dry-run 打在两机正在跑的 v21 字节（`f6879a60`）上：v22 锚点 8/8、v23 锚点 8/8、都幂等、+2,862/+984 B、不碰 dump/position/形状检查/xop/order/sgraph 任何一行。**未做照写**：cast 为什么值 12 而不是别的（「回到了设备」是从哪条臂可分＋后端认领表推出来的，`GGML_SCHED_DEBUG=2` 仍打不出可读的逐图 split 表）；乘法的 +6.03 在 n=6 下不可分，要更大 n 或一条设备常数臂才能单独定价；`nff` 轴本轮没重测（判据已停表，追持平不是本轮的问题）；四 rank 2×2、mode 3 的字节级证明、混合 `ngl` 梯与容量臂长生成仍在。ADR-0018 附录 44、`e3/artifacts/r47-gates.md`、`e3/state/r47-timing.txt`。
- **最后一次 host 往返值 0.84 µs/层，剩下的 61 µs/层 是加速器的价，不是分片的价（round 46，新代码 `apply_tp.py` v21）**：round 41/42 两条候选都成了正式臂，round 45 又把「没人读的 op」定价成 ≤3.06 µs/层，但**每一条臂要么付过界、要么在去掉过界的同时动了别的东西**（`ingraph` 是九个节点＋权重上多一个乘法）。`ggml_map_custom1` 只被 `ggml-cpu.c` 认领，所以 `sentinel` 的每一层都把路由 ids 送到主机再拿回来，专家 GEMM 才能派发。**v21 的新臂 `sgraph`** 用九个加速器认领的节点做**同一个决定**（范围内 → `id−base`，外来 → 装载器那个全零专家）：`x=scale_bias(cast(ids,f32),1,−base)`、`p=clamp(x,0,nl)`、`neg=−clamp(x,−1,0)`、`ids'=cast(p+(nl−p)·neg,i32)`。常数是坑，也避开了：`ggml_new_f32` 在 `no_alloc` 图里会 abort、`ggml_arange` 会建一张**张量**（要落在某个后端上），而 `scale_bias`/`clamp` 把值放在 op 参数里。认领关系是**先读后写**：`GGML_OP_CPY`（`ggml_cast` 建的就是它，这个 ggml 里没有 `GGML_OP_CAST`）、`SCALE`、`CLAMP`、`SUB`、`MUL`、`ADD` 都在 `ggml-cuda.cu` 里，`MAP_CUSTOM1` 不在。**44 腿、8 臂、一对二进制、两个后端**（HIP `--ngl 99` 与 CPU `--ngl 0`）：p50 中位 `ref` **4.970**、`both` **6.374**、`sentinel` **5.951**、`sgraph` **5.965**、`ids` 5.915（故意错）；CPU 侧 `refcpu` **7.662**、`sentinel@cpu` **7.163**、`sgraph@cpu` **7.354**。`sgraph−sentinel` = **+0.84 µs/层，p=0.4177（n=6/6）⇒ 与零不可分**：把最后一个过界整个拿掉，一分钱都买不回来。于是三条读数互相印证——没人读的 op ≤3.06、被读但在 ids 路径上的 op +0.84、去掉掩码 op **连同它在权重上的那个乘法** −26.44（p=0.0022；记录 −23.28/−22.75/−19.81）⇒ **掩码 op 的价不是「它过界」，而是它改写了 GEMM 直接消费的那张 weights 张量**；这个机制本轮**点名但没测**。**第二个结论只要腿、不要代码**：同一个分片、同一根线、同样 16 层，在 CPU 上 `sentinel@cpu−refcpu` = **−31.19 µs/层（p=0.0022，分片反而更快 6.51%）**，在 GPU 上同一晚是 **+61.31**，跨后端差 **92.50** ⇒ 那 61 不是分片的线也不是它的算术，而是**加速器为分片的形状付的钱**（33 宽的专家张量只用 8 个、减半的 GEMM、外来 id 需要的额外节点）；CPU 靠减半算力赢，395 的 GPU 不是算力受限，形状变化就是纯亏。这也解释了为什么五轮拆 op 都够不着持平：钱在 GEMM 形状里，不在上层管线里。**闸门 44/44**：`LEDGER_GATE`、`MASK_GATE` 各 44/44、`MOE_GATE` 35/35、`SENTINEL_GATE` 26/26（`forced_by` 是本臂的 env 值）、**`SGRAPH_GATE` 13/13**（`custom_ops=0`、`gops=9`、`xop_ran=0`，插桩腿 `ids_cb_lines=0`）、`RANKS_AGREE`/`RANK_LOGITS_BITWISE` 各 35/35；ids 全 `48ed5e045be53d2f`（3 条故意错腿 `01b9441f457b407a`）、44 腿 rc 全 0、0 error 行。`sgraph` 持的字节与 `sentinel` **完全相同**（2,322,327,552 B/55.140%/2497.2 MiB）。**身份**：`runner 7bcee8fc`（172,888 B）**与 round 45 逐字节相同**——本轮没碰 runner 源码，重编后仍是同一个二进制，这本身就是「编辑范围」的证据；`libllama 52f15743`（6,092,696 B）两端相同、`llama-graph.cpp f6879a60`、`llama-model-loader.cpp 0561fab9` 与 `include/llama.h b94f5023` **未变**、`libggml-hip`/`libggml-cpu` 构建前后各自不变（A `85b76cd2`/B `14f26248`、`bcabc6d9`），`BUILD_RC=0` errors 0 warnings 0。**判决不变，这是第五次量同一条线**：最好正确臂 `sentinel` 5.951 对 `ref` 4.970 = **+19.74%**（`sgraph` +20.01%，在 0.84 内并列），要持平还得再 **−45.78 µs/层** ⇒ `V14_VERDICT=STOP_SPEED_LINE`；容量句照旧，且本轮在 CPU 后端给了它一列有分辨力的数（`VmRSS` 两 rank 2,636,900 kB 对单机 4,477,068 kB，−41.1%/−1.84 GB）。**未做照写**：权重路径那个机制只点名未测；`GGML_SCHED_DEBUG=2` 没打出可读的逐图 split 表，所以「没有 host 节点」靠 `ops=0`＋缺失的 dump 行＋认领表三件事。ADR-0018 附录 43、`e3/artifacts/r46-gates.md`、`e3/state/r46-timing.txt`。
- **一个没人读的 op 是免费的，所以 65.6 µs/层 从来不是「过一次界」（round 45，新代码 `apply_tp.py` v20）**：附录 39 把掩码对定价成 +88.37 µs/层，留了一个开口——「喂专家 GEMM 的那个 op」带走的 65.6 µs/层里，多少是**过一次界**、多少是 **GEMM 等它**。附录 40 的 `idsidle` 把最直觉的问法否掉了（任何让 ids 变错的臂都被「专家集合不同」支配：−95.8 µs/层的混叠），所以 v20 换个办法定价——**不改它算出的任何 id**，答案仍是 `48ed5e045be53d2f`。三条新臂：`xop`/`xop3`＝把重映射 op **再挂一次/三次**（同一输入、同一函数体，`ggml_build_forward_expand` 进图，**没人读它的输出**）；`order`＝同样两个 op，但把 ids op **建在掩码链之前**（每腿 48 次建图全打 `TP_MASK_ORDER ids_node=41 own_node=45`）。额外那个 op 走的是**函数体相同、但不打 R39 dump 行**的回调，所以插桩腿的路由判据计数不随臂移动；它还会打一行 `TP_MASK_XOP ran=1`，把「节点跑了但不要钱」与「调度器把它丢了」分开。**39 腿、8 臂、同一对二进制**（`runner 7bcee8fc`/`libllama ebd6ad7e` 两端逐字节相同；`llama-model-loader.cpp 0561fab9` 与 `include/llama.h b94f5023` **未变**；`libggml-hip`/`libggml-cpu` 构建前后各自不变 A `85b76cd2`/B `14f26248`、`bcabc6d9`）。客户端 p50 中位：`ref` **4.973**、`both` **6.344**、`sentinel` **5.971**、`xop` **6.020**、`xop3` **6.011**、`order` **6.216**、`ingraph` 6.452、`ids` 5.899（故意错）。精确置换检验（均值，全部重标号）：`sentinel−both` **−23.28 µs/层，p=0.0022**；`order−both` **−8.00 µs/层，p=0.0476**；`xop−sentinel` **+3.06 µs/层，p=0.43**、`xop3−sentinel` **+2.53，p=0.44** —— 即**一个没人等的 op 在分辨率内免费**，三 op 的斜率（每 op +0.84 µs/层）与之一致。于是 `sentinel−ref` 的 62.38 µs/层（round 41 的 65.6）里至多 ~5% 是「一次过界」，~95% 是分片本身、与 op 数量无关；真正要钱的是**在消费路径上**（去掉掩码 op 值 −23.28，其中 −8.00 纯粹是派发顺序）。两个读法被明确否掉：「65.6 是过界」（图内那条把过界完全去掉的臂是 +6.78，九个节点的价高于它去掉的那次过界），以及「恒等 ids 臂能量它」（附录 40 的混叠）。**一个失败照写**：第一版 v20 在 MoE 形状检查里问枚举、而装载器问 `llama_tp_shard_sentinel()`，于是张量建了 33 个专家、检查等 32：每一层都回落到「整层不切」，GEMM 拿全局 id 索引一张 33 宽的张量，两块 GPU 都死在 `quantize_mmq_q8_1 … HSA_STATUS_ERROR_MEMORY_FAULT`（`CLI_RC=143`）；现在装载器那个问题是**唯一真相源**，两端的树都先退回 v19（`b73d7288`）再重打，挂住的进程按 PID 杀掉。**判决不变，这是第四次量**：最好正确臂对单机 **+20.07%**（附录 39/40/41 是 +21.64/+20.98/+22.13），要持平还得再 −46.83 µs/层 ⇒ `V14_VERDICT=STOP_SPEED_LINE`；价值仍是容量句：两 rank 各持 53.692–55.140%、约 7.3 GB/rank、单机的 1.7 倍。ADR-0018 附录 42、`e3/artifacts/r45-gates.md`、`e3/state/r45-timing.txt`。
- **路由判据把每一行都盖上了：两个机制各错一半，348/348 第一次连提示行也 join 上（round 44，新代码 4 文件）**：round 39 把「路由读对了」做成脚本判据时留了一个缺口——多 token 的 prompt ubatch 无法与 `MOE_TRACE` 对齐（第 0 行对、1–4 行不对，316 行里 75 行只被重映射恒等式盖住）；round 41 在 348 行上仍是同样 75 行。本轮把它补上，而缺口其实是**两件事**。① 已知那一半：`TP_SHARD_DBG` 用 ubatch 内的行号，而 trace 用 `token_pos`。② 不知道的那一半：trace 读回来的 ids 张量是 `ggml_argsort_top_k()` 的**视图**（一个 token 的 8 个槽相距 4 B，两个 token 相距 `n_expert*4`），而原来是一次 `ggml_backend_tensor_get(t, buf, 0, n*4)`——**按连续内存拷，完全不看 `nb[]`**，于是多 token ubatch 的第 1 行以后都是从 token 0 那一行中间读出来的；第 0 行永远对、单 token ubatch 永远对，这正是 round 39/41 记成「行号不是合法 join 键」的那个签名。把它和 ① 分开的证据是第一版 v19 的一条腿：带上 `tok=` 之后提示行 0 能 join、1–4 不能，而**最后一层被 `inp_out_ids` 裁成一行的那条也 join 上了**——错的 `tok` 列解释不了这个图案，连续读一份带步长的视图可以。**v19（4 文件、零算术）**：`include/llama.h` 声明 `llama_tp_ubatch_pos()`；`llama-graph.cpp` 存每轮执行的位置、dump 多出 `sent=`/`n_pos=`/`n_row=` 与逐行 `tok=`；`llama-context.cpp` 在 `graph_compute()` 之前调用它；`llama-moe-trace.h` 改成按张量自己的步长逐行拷（`ne[2] > 1 ? nb[2] : nb[1]`）。`sent=` 不是装饰：没有它判据分不清 `both` 臂的 0 与哨兵臂的 `n_local`，它把哨兵腿上 348 行里的 347 行报成坏重映射（第一腿实测）。**位置必须按执行取，不能按建图取——这是本轮留下的第一个失败**：第一版 v19 把位置挂在 mask 对象上，而 mask 是 `build_moe_ffn` 建图时创建一次的；`llama_context::process_ubatch` 只要 `res->can_reuse(gparams)` 就复用上一张图，于是 mask 比它的 ubatch 活得久。那一版实测：两个预热 decode 步 16/16 层 join 上、prompt 15/76、**prompt 之后的每一步 decode 0/16**（全部打 `tok=0`，即第一个 ubatch 的位置）。**结果**：两条插桩腿（同一二进制、`MOE_TRACE` + `TP_SHARD_DBG=all`）`ROUTE_CHECK ... JOIN=pos tp_dump_rows=348 joined=348 ROUTE_READ_OK=348 ROUTE_READ_BAD=0 REMAP_OK=348 REMAP_BAD=0 uncovered_rows=0 own_slots=1352 foreign_slots=1432 verdict=1`，两腿逐位同值；覆盖率 348/348（addendum 36/38 的 241/316、273/348），75 行 prompt 不再只是被恒等式盖住；`nff` 对照腿（每个专家都在、不建 mask、无行可 dump）打出 `tp_dump_rows=0 verdict=0`、`POS_GATE=0 reason=no_dump_lines`——没有东西可 join 的检查不算通过，也不会偶然通过。**身份**：`runner 4cfee5bf`（172,888 B，**未变**，v19 不碰 runner）、`libllama b35aec74`（6,088,328 B）两端逐字节相同、`llama-graph.cpp b73d7288`、`include/llama.h b94f5023`、`llama-model-loader.cpp` 仍 `0561fab9`、`libggml-hip` 构建前后各自不变（A `85b76cd2`/B `14f26248`）⇒ 主线 1 判定未扰动。**9 腿（6 条计时腿、3 条插桩腿全部不进中位）**，p50 ms/token 中位：`ref` **4.975** [4.969..4.976]（p99 5.488、198.60 tok/s）、`moeshard`+`sentinel` **6.076** [5.989..6.118]（p99 6.816、161.46 tok/s）、插桩腿 6.581/6.531 与 `nff`+dump 5.434 只做记录；稳态（step 2..14）5.00 对 5.90–6.10 ms/step；账本每腿不变（`moeshard` 2,322,327,552 B/55.140%/2497.2 MiB、`nff` 2,261,379,072/53.692%/2439.2 MiB、单机 100.000%/4299.2 MiB，VmRSS 409.1–414.9 MB），ids 全 `48ed5e045be53d2f`、两 rank 逐位相同。**判决**：`moeshard−ref` = **+1.101 ms/token = +68.81 µs/层（+22.13%）**，阈值 >10% ⇒ **速度线继续停着**（这是这条线第三次被量：+21.64%、+20.98%、+22.13%，三个二进制一个结论）；本轮没有一条腿把它重开，容量句仍照 addendum 40：两 rank 各持 53.692–55.140%、约 7.3 GB/rank、单机的 1.7 倍，轴应优先 `nff`。**一条语料勘误照写**：v19 之前所有来自多 token ubatch 的 `MOE_TRACE` 记录，第 1 行以后都是错偏移读出来的（格式没变）；没有任何已发闸门依赖那些行（正确性靠 ids/logits，G3–G6 是 decode 步），但拿旧 trace 跟新 trace 比 prompt 行会不一样。ADR-0018 附录 41、`e3/artifacts/r44-gates.md`、`e3/state/r44-timing.txt`、`e3/state/r44-route-t2.json`。
- **两条分片轴在两台机器上不成立，53.692% 因此是地板而不是选择（round 43，新代码 4 文件）**：round 42 把专家维分片的价值改写成容量（每 rank 持 53.692%、设备 2439.2 MiB），本轮问它引出的下一个问题——两条**装载期**分片轴能不能叠加。`--tp-shard-experts 1 --tp-shard-nff 1` 以前是**静默跑成 mode 2 并把专家那条要求丢掉**（runner 把 mode 推成 `nff ? 2 : experts`），所以那一对从来不是一条臂，只是一行看起来像臂的命令。v18 把它做成 **mode 3**：每个 rank 只持自己那段专家、每张再切一半 n_ff，`TP_SHARD mode=3` 逐腿打出来、闸门读回来（静默回落到 mode 2 正是要除掉的那种失败）。落在文件上：`llama-model-loader.{h,cpp}` 的 `expert_lo`、n_ff 组装器改走「从 expert_lo 起 n_local 个专家」、n_ff 元数据路径上也减 `ne[2]`、零专家按**一个减半专家**计价，以及**两条轴有一条切不动就 `throw`**（装整张会让局部专家图拿到整矩阵，AllReduce 再把两 rank 的完整贡献相加——一个看起来合理的错答案）；`llama-graph.cpp` 三行（全局轴 3、`tp_pre` 接受 `axis >= 2`、图内 v4 视图对两个装载期半片都关掉）；`runner.cpp` 的 mode 表达式 + 该行 + 帮助文本。**v18 也是第一个打在「已打过补丁的树」上的补丁**，applier 因此多了入口判定（见到 v17 marker 就只跑 v18——v14 的逐步锚点是照着 v17 重写过的结构写的），构建日志会打印走了哪条链。同一对二进制：`runner 4cfee5bf`/`libllama 6be6316c` 两端逐字节相同、`llama.h` **未变**、`libggml-hip` 构建前后各自不变（A `85b76cd2`/B `14f26248`）⇒ 主线 1 判定未扰动。**每臂 3 腿共 18 腿**，p50 中位：`ref` **4.976**、`nff` **4.637**、`moeshard`+`sentinel` **6.020**、`twoaxis` 4.804（**不成立**）、`twoaxneg` 4.071、`nffneg` 3.919（后两条故意错）。**顺手补上 round 42 缺的同轮对比**：`nff` 比 `moeshard` 快 **1.383 ms/token** 且持得**更少**（53.692% 对 55.140%，因为每个专家都在、没有外来 id，也就不需要哨兵和掩码），`moeshard` 对单机 **+20.98%** 复现 round 42 的 +21.64%（跨一轮、跨一次构建稳定）。**为什么 mode 3 在两条 rank 上不可能对，是算术不是 bug**：n_ff 切两半时一个专家的 FFN 必须**两半都加**，而专家分片把专家 e 的整个 n_ff 放在一个 rank 上——两条都切就只剩 `(e, 前半)`、`(e, 后半)` 无人持有（对端那个槽是外来 id，即零哨兵），于是每个本地专家的 FFN 少一半；要让每 rank 持四分之一，每个专家的两半就必须落在不同 rank，也就是两个 rank 都得持**全部**专家——那是 mode 2，不是叠加。**四条 rank（2 专家 × 2 n_ff）才成立，那是机器数量问题，不是本代码的旋钮**。实测与算术一致：logits `rel` 在正确臂是 1.871e-02（`nff`）/2.263e-02（`moeshard`，就是每个正确 TP 臂都有的重结合类），而在 `nffneg`（每个专家都少一半、未求和）是 9.870e-01、`twoaxis` **1.070e+00**、`twoaxneg` 1.126e+00 ⇒「丢掉一半 n_ff」这一类在两条独立臂上都落在 `rel ≈ 1.0`，mode 3 就在里面；且 mode 3 的两个 rank **逐位相同**（`RANKS_AGREE=1`/`RANK_LOGITS_BITWISE=1` 三腿全过）——集合算子与 id 重映射都在工作，缺的是没人持有的张量。**未分辨**：`expert_lo` 这条只被 mode 3 走到的装载路径若有偏移 bug 会有相似签名；要把它从「推理」变「证明」，最便宜的做法是把一张组装好的张量与其文件区间逐字节比对（本轮没做）。**容量（本轮交付）**：`ref` 4,211,730,432 B/100.000%/4299.2 MiB、`nff` 2,261,379,072/53.692%/2439.2 MiB、`moeshard`+`sentinel` 2,322,327,552/55.140%/2497.2 MiB、`twoaxis` 1,316,677,632/31.262%/1539.2 MiB（VmRSS 399.8–405.2 MB）；哨兵的零专家仍是 60,948,480 B 与 58.0 MiB，而两条轴时一个**减半**专家正好 30,474,240 B（同一单位的一半，组合该有的价）。按各自实测的 MiB/持有-GB 外推到单机每 rank 的 4299.2 MiB（算术，非实测）：`nff` **7.42 GB（1.76×）**、`moeshard` 7.25 GB、`twoaxis` 11.76 GB（不可用）。**所以这台对机的容量句是：两 rank 各持 53.692–55.140%，在今天的每 rank 设备预算下约装 7.3 GB 文件——单机的 1.7 倍**；31.262% 这个脚印真实存在且已实测，但它属于一条算不出模型的臂，这正是 53.692% 是**地板**的原因——再往上要四条 rank，机器没到之前天花板就是它（要零专家则是 55.140%），而轴应当优先 `nff`：持得更少、还更快。闸门 18/18 文件：`LEDGER_GATE=1` 全过、`MASK_GATE=1` 18/18（**单机腿不再打 0**，round 42 尾部的修法在真矩阵上确认）、`MOE_GATE=1` 12/12、`SENTINEL_GATE=1` 9/9、`TWOAXIS_GATE=1` 6/6、`ARM_GATE=1` 15/15、`RANKS_AGREE`/`RANK_LOGITS_BITWISE` 9/9 与 6 条关通信对照的 0（设计内）、36 份日志 0 error。ADR-0018 附录 40、`e3/artifacts/r43-gates.md`、`e3/state/r43-timing.txt`。
- **掩码 op 真的拿掉了：两条候选都成了正式臂，一条成立一条不成立，判据把速度线停了（round 42，新代码 5 文件）**：`TP_MASK_OPS` 扩到六值。`sentinel`＝装载期让**每张专家张量多挂一个全零专家**（`ne[2]=n_local+1`；文件里没有这些字节——读循环仍只读那半，等异步上传同步完再补零），外来 id 被**指过去**而不是乘掉，于是只剩重映射一个 custom op；被 mmap 的张量就是文件本身、装不下这个零专家，所以 `runner` 在该臂把 `--load-mode auto` 自动升成 `none` 并打出来。`ingraph`＝掩码改成图内算（`cast` + 两个 `arange` 阈值 + `sub` + `step` + `sub`，九个节点、无 custom op），外来槽靠 0/1 掩码乘掉。`idsidle`＝重映射体写常数、故意错。**首版 `ingraph` 撞死在 llama.cpp 图构建的 `no_alloc` 上下文**（`ggml-cpu.c:769: GGML_ASSERT(!ggml_get_no_alloc(ctx)) failed`，两端 0.9 s），改用 `ggml_arange`（值是 op 参数、执行期生成）后跑通——**规则：图里的常数用 `arange`，不用 `ggml_new_f32`**。**每臂 3 腿，同一二进制**（`runner 2a943184`/`libllama e03da564` 两端逐字节相同，`libggml-hip` 构建前后各自不变 A `85b76cd2`/B `14f26248`）p50 ms/token 中位：`ref` **4.968**、`both` **6.360**、`sentinel` **6.043**、`ingraph` **6.436**、`idsidle` 4.827（故意错）。**两条账闭合**：`both−ref` **+87.00 µs/层**（round 41 的 88.37，差 1.5%）、`sentinel−both` **−19.81 µs/层**（正确臂拿到 22.75 的 87%，区间不相交）、`sentinel−ref` **+67.19** ⇒ 22.75+64.25=87.00。**两个负结果**：`ingraph−both` **+4.75 µs/层**（九个 GPU 小节点 ≈ 一个 op 的过界 ⇒「无 host 往返」不等于免费）；`idsidle` 比 `both` 快 1.53 ms、比单机还快——全槽指同一专家使一层八次专家 GEMM 只读一张权重矩阵（batch 1 访存受限），所以 **−95.8 µs/层 是「专家集合不同」的价**，任何让 ids 变错的臂都被这个混叠支配 ⇒ round 41 提议的 65.6 拆分实验**不成立**（且恒等 ids 本身还是越界读）。**判决**：最好正确臂 6.043 对 `ref` 4.968 = **+21.64%** > 10% ⇒ **停止 R4 专家维分片的速度线**；容量侧照写（`both` 53.692%/2439.2 MiB、`sentinel` 55.140%/2497.2 MiB、VmRSS 413 MB、单机 100.000%/4299.2 MiB）。ADR-0018 附录 39（并把该轴的「更快」改写为「装得下更大的模型」）、`e3/artifacts/r42-gates.md`、`e3/state/r42-timing.txt`。
- **round 41 那两条候选的落地顺带修了两个坑（round 42，实测）**：① 图里的常数不能用 `ggml_new_f32`（见上）；② applier 按版本 marker 幂等，所以改完 `ingraph` 必须先从 `/tmp/e3tp-v17` **revert** 再打，否则树上留着会崩的那一版——两次构建的现场都留档（`r42-build-A.txt` 与 `r42-build2-A.txt`）。dry-run 27/27 锚点且幂等；闸门 15/15：`LEDGER_GATE=1`、`MOE_GATE=1` 12/12、`MASK_GATE=1` 12/12 TP 腿（单机腿打印 0 是 `grep -c` 零匹配时 `|| echo 0` 把计数拼成 `0\n0` 的老毛病，语义仍是「单机没有这一行」）、`SENTINEL_GATE=1` 3/3（`widened=48 forced=1 zeroed_lines=1`）、`INGRAPH_GATE=1` 3/3（`gops=9`）、`ARM_GATE=1` 15/15、`RANKS_AGREE=1`/`RANK_LOGITS_BITWISE=1` 12/12、30 份日志 0 error。- **掩码的价是「过一次界」，不是按字节（round 41，新代码 `apply_tp.py` v16 + 故意错的对照臂）**：round 39/40
  把 R4 v6 掩码的价算了两遍（87.5 与 90.4 µs/层，差 3%），都停在「两次 D2H/H2D = 假设」。v16 让这对
  CPU 侧 custom op 变成可选择的：`TP_MASK_OPS=both`（默认，=round 40 的臂）/`ids`（只留 id 重映射：外来专家槽
  照原路由权重读本地 0 号，**故意错**，但重映射正是把 id 压进 `[0,n_local)` 的那个 op，所以天然读不出界）/
  `maskidle`（两个 op 都在，掩码体只写 `1`，同样故意错）。每腿打一行 `TP_MASK_MODE mode= ops= first_layer=`，
  `MASK_GATE` 把它读回来——静默回落到默认会把三个臂变成一个臂量三遍。**每臂 3 腿，同一二进制**（`runner
  987b57d1` 未变、`libllama 496ff351` 两端逐字节相同、`libggml-hip` 构建前后各自不变 A `85b76cd2`/B
  `14f26248`）p50 ms/token 中位：`ref` **4.976**、`both` **6.390**、`ids` **6.026**、`maskidle` **6.326**。差分：
  `both−ref` **+88.37 µs/层**、`ids−both` **−22.75 µs/层**、`maskidle−both` **−4.0 µs/层**（该臂 3 腿跨度
  124 µs）⇒ **≥95% 的价与掩码算术无关**；去掉一个 op 只值 22.75，其余 65.6 跟着「喂专家 GEMM 的那个 op」；
  两条通向「不掩码」的独立路径给出**同一组 ids**（`01b9441f457b407a`）——knob 确实生效。**负结果/未做照写**：
  把掩码 op 真正去掉（值 22.75 µs/层，本臂约 6%）的哨兵专家或图内掩码都没做；那 65.6 已定位未解释；
  route-check 的 75 行缺口未补。ADR-0018 附录 38、`e3/artifacts/r41-gates.md`。
- **补丁自己的 bug 被自己的 gate 抓到（round 41，实测）**：v16.0 把 `maskidle` 的值比较写成 `idle`，于是
  `TP_MASK_OPS=maskidle` 回落到 `both`——`MASK_GATE=0 want=maskidle got=both`、`IDS_VS_REF=same
  (expect_wrong=1)`、`ARM_GATE=0 reason=no_change`，三条读数指向同一件事：那个臂跑的是对照。修法不是换
  marker 而是把 parse 做成**可升级步骤**（已经报 v16 的树也会被修：原地 +376 B，`marker`/`ones_ternary`/
  `ids_guard` 不变，`e3/state/r41-dryrun2.txt`），两端 5 s 重编、0 warning，**整轮矩阵重跑**；坏的那一轮
  （`r41-legs-run.txt`）与引用的那轮（`r41-legs-run2.txt`）并存留档。
- **`p99` 一直是第 0 步：起振两次被移出计时窗（round 40，新代码 `runner.cpp` v15 + 负结果）**：round 39 把
  「`nff` 的 p99 没变好」当开口留着；它其实是**样本数造成的**——`-n 16` 只有 15 个 decode 样本，`p99` 就是十五个里
  最大那个，而最大的永远是 decode 第 0 步。`runner.cpp` 从 round 32 起就打印 `DECODE_MS`，只是 round 39 的 gate
  过滤器把这行丢了，样本躺在宿主 `/tmp` 里一轮（本轮从 round 39 自己的原始日志取回）：`ref` w0
  `6.7 10.3 5.0 5.0 …`、`nff` w0 `9.7 8.4 4.6 …`、`moeshard` `12.9 10.9 6.1 …`、CPU `8.3 8.1 7.7 …`
  ——**第 0、1 步是起振，第 2–14 步平到 ±0.1 ms**。新开关 `--warm-decode N`：进 prompt 之前跑 N 次 decode 形状的
  真图（pos 0、seq 0、每步 `llama_synchronize()`），随后 `llama_memory_seq_rm(mem,0,0,1)` 把那个 cell 丢掉，prompt
  照原样重写 `[0,n_p)`；默认关，打 `WARM_DECODE want= done= first_ms= total_ms= token= seq_rm=`。**transparency 是比出来
  的**：`ref` w0 与 w2 的 logits 逐字节相同（`c957eca747f7c90d`）且等于 round 39 的单机参考文件，11 条正腿 ids 全
  `48ed5e045be53d2f`、text 全 `db7f535faf5883ab`，负向对照仍 `800dd82cc4188b83`/`cab95a059f730597`、
  `RANKS_AGREE=0`，`seq_rm=1`，账本与 2439.2 MiB 设备足迹不变。**收益（每臂 3 腿，同二进制
  `runner 987b57d1`）**：`ref` p99 9.916→**5.469**、tok/s 184.246→**198.81**；`nff` p99 9.898→**5.693**、
  tok/s 185.752→**205.14**；同口径下 `nff` 对单机 **p50 −0.277 ms（−5.6%）、p99 +0.224 ms、tok/s +3.2%**
  ——尾巴变小了但没消失。**负结果照写**：它不缩短整条运行，只把工作量移出计时窗（`nff` 端到端
  165.5→177.8 ms，+7.4%），固定开销约 +20 ms 对每步省 0.65 ms ⇒ 约 `-n 32` 以上才划算；`wd=1` 不够
  （`ref` 第 1 步仍 9.709 ms，因为 prompt 挤掉了缓存的 decode 图，共 3 次构图）。
- **两条仪表事实（round 40，实测）**：① `moe_load_split` 数的是**构图次数**：正常 2 个形状 = 32 个 MoE 层决策，
  带 `--warm-decode` 是 **48**（decode 为预热建一次、prompt、再建一次）。第一轮矩阵按 32 断言，于是对一个切分
  完全正确的臂打了 `MOE_GATE=0`（`0 + 48 == 48` 本身成立）；按 48 重跑三腿 1/1/1。② 用 `bash -s` 走 SSH 会丢
  脚本剩余字节：gate 的 collect 阶段那条 `ssh user@host-b "..."` 没有重定向 stdin，内层 ssh 把外层脚本吃掉了，
  第一轮矩阵在第一条双 rank 腿之后静默结束（exit 0）。harness 改成上传脚本后 `bash <file> </dev/null`。
- **路由打点变成脚本判据，v6 掩码第一次有价（round 39，新代码 `apply_tp.py` v14 + 负结果）**：① v7 的
  `TP_SHARD_DBG` 在 `llama_tp_shard_map()` **之前**打印目标张量，所以自 round 33 起每一列 `out=` 都是分配器残留；
  v14 把顺序改成 map → dump，并让行里带 `(step, layer, row)`——`step` 取自 `llama_moe_trace::ubatch_seq()`，与
  `MOE_TRACE` 同一计数器，于是「路由读对了」可以按 `e3/scripts/r39_route_check.py` 对账。一腿 `moeshard` 实测：
  **241/241 单行（decode）打点的 `in` 等于路由选的 ids，316/316 行满足 `out[i]=in[i]-base`（本人专家）否则 0**
  （本人槽 1,232 / 外来槽 1,296），`verdict=1`。**留一条不成立项**：5 token 的 prompt ubatch 里 dump 的第 1–4 行
  与 trace 的 `token_pos` 1–4 对不上（第 0 行对得上），所以行号不是多 token ubatch 的合法 join 键，那 75 行只被
  「remap 恒等式」覆盖；下一步是把 ubatch 的 pos 打进 dump。为此先补一个前提：构建树的 `llama-moe-trace.h` 还是
  round 23 之前的旧版（没有 `step`/`ubatch_seq`），两端换成仓库里那份（`2b6a488e`，只观测、不启用时零副作用）。
  ② **两个计数器分开**：`moe_sliced` 只记图侧切片、`moe_load_split` 记 v8 装载期半份、`moe_layers` 为两者之和；
  round 38 那种 `moe=0 moe_sliced=32` 的读法不再可能，新增 `MOE_GATE` 15/15 通过。③ **冗余组合改成报错**：
  `--tp-moe 1 --tp-shard-nff 1` 在解析处 `rc=2`（实测 0.084 s，未起传输、未装载），因为 round 38 已证明它就是
  nff 多打一个字段。④ `WEIGHTS.shard_pct` 改名 `shard_share_of_held`（86.246 是「切法占已装载的份额」），与
  `held_pct_of_file`（53.692 是「一个 rank 占整个模型的份额」）并排不再能被互换。ADR-0018 附录 36。
- **`moeshard` 比 `nff` 慢 1.72 ms 的原因：掩码约 90 µs/层（round 39，实测 + 算术）**：同账本
  （2,261,379,072 B / 48 张分片张量）、同设备足迹（2439.2 MiB）、每臂 3 腿：`nff` **4.663** ms/token
  → `moeshard` **6.383**（+1.72），而单机 **4.979** → `moeshard` **+1.40 ms**，即它在做单机自己的整份算术时更慢；
  `moe`（图侧 n_ff 视图、整份权重）**4.936**，离参考只有 0.04 ms。于是
  `(6.383 − 4.936) / 16 = 90.4 µs` 每 MoE 层就是那两次 `ggml_map_custom1`（`[8, n_tokens]` 整数）的价
  ——作对比，附录 24 给一次图侧集合算子的价是 40.6 µs。机制读作「每层多两次 D2H/H2D 往返」，是带数的假设，
  未证明；能拆开它的实验是 `TP_NO_MASK` 臂（ids 原样传过去、结果故意错）。ADR-0018 附录 36 §5。
- **插桩本身有价（round 39，实测）**：同一 `nff` 臂 p50 **4.663**（干净）对 **5.471**（开 `MOE_TRACE` +
  `TP_SHARD_DBG=1`），`moeshard` 6.414 对 6.828（全层 dump）⇒ 路由腿是测量腿，不能当计时腿（+0.81/+0.41 ms 是
  256–316 行日志的价）。ADR-0018 附录 36 §6。
- **账本补上「计划侧」：`shard_file` / `shard_resident` / `held_pct_of_file`（round 38，新代码 `apply_tp.py` v13）**：
  v12 的分母只回答了「这个进程装了多少」，回答不了 R4 的那句话——多少是半份、多少是两端各一份。v13 在
  `create_tensor()` 登记分片计划处**每张量调用一次** `llama_tp_weights_note_plan(file, resident)`（整张量字节 vs
  缩小后的 `ne[]`），由 `llama_tp_weights_shard_file()` / `_shard_resident()` 导出；v12 的 `bytes_all` 保留为
  **观测侧**，两个都打印，所以「计划与读循环一致」是运行时事实而不是论证。实测（30 腿）：
  `ref` **4,211,730,432**（held 100%）；`nff`/`moeshard`/`combo` **2,261,379,072 = 311,027,712（未分片）
  + 1,950,351,360（3,900,702,720 的一半）**，`held_pct_of_file=53.692`、`saved=1,950,351,360`、48 张分片张量；
  与 GGUF 文件差的 1,781,344 B 是元数据与对齐。**两种切法账本逐字节相同而 logits 不同**
  （`ab41e8bfe6a00d00` vs `38243a139cefdbb5`）⇒ 字节数描述不了切法、哈希描述不了内存。gate 新增
  `LEDGER_GATE`（计划 vs 观测、`all == unsharded + half`、`saved == file - half`、`EXPECT_ALL` 跨腿一致），
  30/30 通过。ADR-0018 附录 35 §1。
- **v9/v10 里程碑进 `E3_STAGE` 门，实测它的代价是零（round 38，新代码 + 负结果）**：`llama-impl.h` 新增
  `E3_STAGE(...)`（`E3_CTXSTAGE` 未置位时不打印），13 个站点（`llama-context.cpp` 8、`llama-model.cpp` 4、
  `llama-graph.cpp` 1）从 `LLAMA_LOG_WARN` 改走它，默认关闭。同一二进制、同一臂 A/B：209 行/腿 → 0 行，
  p50 **4.973** 对 **4.979**（−0.006 ms，−0.12%）、p99 9.623 对 9.803，都在腿间散布内、方向还是「开着更快」
  ⇒ 这类插桩**没有可测时间代价**，留门的理由是日志噪音（round 37 的「288+418 行/腿」不是代价估计）。
  ADR-0018 附录 35 §2。
- **每臂 8 腿：0.3 ms 稳，tok/s 优势第一次区间不相交；`--tp-moe 1 --tp-shard-nff 1` 被证明冗余（round 38）**：
  同一 `runner 02f0131c1ff07b02`（172,704 B）、`libllama 722c6c110d729918`（6,075,384 B）两端逐字节相同，
  `libggml-hip` 仍是 A `85b76cd2…` / B `14f26248…`（重编前后哈希不变）。p50 ms/token 中位 [min..max]：
  单机 **4.979 [4.976..4.983]**（p99 9.803、184.293 tok/s、409,564 kB、4299.2 MiB）、
  **`nff` 4.646 [4.639..4.657]**（p99 10.553、**187.873 [185.039..191.322]**、417,374 kB、**2439.2 MiB**）
  ⇒ **−0.332 ms（−6.67%）与 +1.94% tok/s 的区间都不相交**；p99 重叠，所以是「中位数赢、尾巴不赢」。
  `combo` 2 腿的 logits 与 `nff` **逐字节相同**、账本相同、p50 4.643 ≈ 4.646 ⇒ 该组合冗余，下一步让 CLI 拒绝。
  混合梯（1 腿/格）：宿主节省 ngl4 −1.444 GiB（−41.6%）、ngl8 −1.006 GiB、ngl12 −0.568 GiB、
  ngl99 **+7,810 kB（+1.9%）**；设备差 −1920.5/−1920.0/−1696.9/−1860.0 MiB ⇒ 全卸载后宿主节省消失（权重在
  显存），混合档才是两个内存同时动的档位。6/6 logits 哈希与 round 37 逐字节相同 ⇒ v13 数值透明。
  ADR-0018 附录 35 §3–§6。

- **装载账本有了分母：`weights_bytes_all`（round 37，新代码 `apply_tp.py` v12）**：`weights_bytes_loaded`
  是在"分片张量被读"那一行累加的，所以它答的是分片省了多少——`moeshard`（32/64 专家）与 `nff`（每专家一半
  中维）都报 1,950,351,360 B，`moe`/单机报 0。v12 新增 `llama_tp_weights_count()`，在
  `load_all_data()` 的每张量循环里对**每个** file-backed 张量累加 `ggml_nbytes()`（mapped/拷贝、分片/整张
  都算同一件事），由 `llama_tp_weights_all()` 导出；`runner` 用**独立的 `WEIGHTS` 行**打印它，单机参考腿
  也有（`TP_MOESTAT` 只在 world>1 存在，而分母必须在参考上也在）。实测：ref/refcpu/`moe`
  **4,211,730,432 B**、`moeshard`/`nff`/`nff mix8` **2,261,379,072 B**，`bytes_sharded` 1,950,351,360
  （`shard_pct` 86.246）—— 差额**恰好等于**旧计数器 ⇒「每端只持 53.7%、少 1,859.9 MiB」由两个计数器互证，
  不再从 VmRSS 反推。计数定义在张量上而非文件上：文件 4,213,511,776 B，差的 1.78 MB 是 GGUF 元数据与对齐。
  gate 新增 `WEIGHTS_GATE`，18 条腿全 1。ADR-0018 附录 34 §1。
- **混合档第一次让设备与宿主两个内存同时有数（round 37）**：`--ngl 8`（16 层里 8 层上 device），同一 prompt、
  同一二进制：`ref` mix8 p50 6.248 / 140.2 tok/s / 设备 **3462.2 MiB** / VmRSS after_load **2,664,504 kB**；
  `nff` mix8 两腿 p50 5.430/6.230 / 164.1/144.3 tok/s / 设备 **1542.2 MiB** / VmRSS
  **1,609,188 / 1,609,096 kB** ⇒ 宿主 **−1,055,316 kB（−1.006 GiB，−39.6%）**、设备 **−1920.0 MiB**，
  同一条腿上两个数都变小，而且不比它的参考慢（2 腿，方向而非数字）。ADR-0018 附录 34 §2。
- **`nff` 在 GPU 上持住两条轴（round 37，每臂 3 腿，`runner 0f039453c408a9bb` / `libllama
  c4dce9ed9ad19596`，两端逐字节相同）**：p50 ms/token（中位）单机 **4.972**（184.180 tok/s、4299.2 MiB）/
  `moe` **4.937**（176.417、4299.2）/ `moeshard` **6.368**（140.861、2439.2）/ **`nff` 4.698**
  （184.599、2439.2）、CPU 参考 7.656（130.185）。⇒ 对单机 −0.274 ms（−5.5%）但 tok/s 只 +0.2%（区间重叠）；
  对 `moe` −0.239 ms（−4.8%）/+4.6%；对 `moeshard` −1.670 ms（−26.2%）/+30.9%。13 条正确腿 ids 全
  `48ed5e045be53d2f`（＝单机 GPU ＝单机 CPU）、`RANKS_AGREE=1`、`RANK_LOGITS_BITWISE=1`；负向对照 2 腿
  `800dd82cc4188b83`/`cab95a059f730597`、`calls=0`。
- **两轴 logits 逐字节相同（round 37）**：`moe`（整张量在内存、图里取半视图）与 `nff`（装载期只读那一半）
  产出**同一个** `ab41e8bfe6a00d00`，两 rank、两臂、且与 round 36 同名腿相同 ⇒ 装载期半张量相对图侧视图
  **数值零代价**；`moeshard` 不同（`38243a139cefdbb5`，外部专家乘 0 改变了槽位和的结合方式）。
- **R4 一条臂同时拿到两条轴：`--tp-shard-nff` 在 GPU 上跑通（round 36，每臂 3 腿）**：装载期按中维切一半的
  那条臂（v8）修好之后第一次跑完。同一 `runner d98b02a836c132e1`（172,552 B）、`libllama 767f729aef96db4a`
  （6,075,072 B）两端逐字节相同，`libggml-hip` 仍是 ADR-0018 附录 31 判定过的那一对（本轮不碰 `ggml-hip/`、
  也没重编它）。p50 ms/token（p99 / tok/s / VRAM after_load）：单机 GPU **4.980/4.979/4.973**
  （10.157/10.268/9.664、183.6/183.2/184.8、4299.2 MiB）；`moe`（v4 图视图）**4.931/4.934/4.947**
  （11.032/11.449/10.632、177.4/178.3/177.9、4299.2）；`moeshard`（v6 专家轴）**6.295/6.280/6.307**
  （12.514/12.936/12.471、141.7/142.0/142.2、2439.2）；**`nff`（v8 中维轴）4.629/4.675/4.624**
  （11.601/10.985/10.232、184.9/187.1/189.1、**2439.2**）。即：对 `moe` p50 −0.30 ms（−6.2%）、tok/s
  +4.2…+6.4%、每端 **−1860.0 MiB**；对单机 p50 −0.35 ms、tok/s +1.5…+2.9%；对 `moeshard` p50 −1.65 ms
  （−26%）、tok/s +30…33%、同显存。13 条正确腿 ids 全 `48ed5e045be53d2f`（＝单机 GPU ＝单机 CPU 参考）、
  `RANKS_AGREE=1`、`RANK_LOGITS_BITWISE=1`、error 0；`rel=2.949e-02` 是 v4/v8 同源的重结合，不是失败项。
  负向对照 2 腿（`--tp-shard-nff 1 --tp-no-comm`）：cli `800dd82cc4188b83` / srv `cab95a059f730597`、
  `RANKS_AGREE=0`、`calls=0`、p50 3.93。
- **RSS 账：五个采样点，含一条负结果**：`MEMSTAT` 新增 `after_model_load` 一点，全部读 `/proc/self/status`。
  GPU 后端 `after_load`：ref 409,520 / `moe` 416,168 / `moeshard` 415,916 / `nff` 417,392 kB —— **四臂 8 MB
  以内，看不出 1860 MiB 的差别**（权重在显存）；`nff` 在 `after_model_load` 反而高 4 MB，是 `--load-mode none`
  用宿主缓冲拼半张量的代价，到 `after_load` 已收敛。CPU 后端同一问题有干净答案：`nff` **2,580,432 kB/端** 对
  单机 `refcpu` **4,477,068 kB** ⇒ **−1,896,636 kB（−1.81 GiB，−42.4%）/端**，两端 ids 不变；并顺带得到 CPU
  后端 TP 的第一次正结果（6.042 对 7.631 ms/token、159.6 对 130.6 tok/s）。
- **故障定位仪表（round 36）**：`runner` 装 `SA_SIGINFO` 处理器，打印中断上下文的
  `si_addr`/`RIP`/`dladdr` 结果并扫描被打断的栈（信号处理内的 `backtrace()` 只给 2 帧，就是它自己加 libc
  trampoline —— 这段写进注释免得再试）；`STAGE` 标记装载/建上下文两段；`apply_tp.py` **v9** 在
  `llama-context.cpp` 打 8 个 `CTXSTAGE` 里程碑、**v10** 在 `llama-model.cpp` 打 4 个并在 `build_moe_ffn`
  头部打印三张专家张量的 `ne[]`。这三个一起把故障从"装载期某处"缩到"`build_moe_ffn` 的第一条语句"。
- **`apply_tp.py` v8：把 `n_ff` 的一半搬到装载期（接线通了，装载末尾崩）**：新开关 `--tp-shard-nff 1` 让
  loader 只读每端自己那一半中维——`ffn_up_exps`/`ffn_gate_exps` 切 dim 1（每专家一段连续 run，一次
  `seek`+`read_raw`），`ffn_down_exps` 切 dim 0，而那是**量化收缩轴**（256 元素块），只能按行重排：读整专家
  → 每个 2048 行的行首拷前半 → 每专家一次 `ggml_backend_tensor_set()`。图侧加"半张量已就位"分支：`axis == 2`
  时**跳过 v4 的视图**（再切一次会把半张量切成四分之一，产物还像样），三个专家 GEMM 直接用半张量，槽位求和后的
  AllReduce 照旧补全。读侧核对过：`blk.3.down` 1,179,648→589,824 B/专家（576→288 B/行，q4_K）、`blk.0.down`
  1,720,320→860,160（840→420 B/行，**q6_K**——同一模型 down 有两个量化档）、`blk.15.up` 1,179,648→589,824
  （1152 B/行 × 512 行），48 个分片张量走到文件尾 4,201,256,544/4,213,511,776。**然后 `rc=139`**：`strace`
  收尾 `SIGSEGV si_addr=NULL`（空指针），`--ngl 0` 与 `--ngl 99` 同一位置（`load_all_data()` 之后、
  `after_load` 之前），同二进制 `moeshard`（含 `--load-mode none`）正常 ⇒ 不是装载模式的锅。三个候选与最小复现
  写进 ADR-0018 附录 32 与 `e3/artifacts/r35-gates.md` §3。
- **`--load-mode` 与 `TP_MOESTAT` 扩项**：`runner` 新增 `--load-mode auto|none|mmap|mlock|direct`（`auto` 与
  `--tp-shard-nff` 同时出现时强制 `NONE` 并打 `LOAD_MODE none (forced by --tp-shard-nff)`；显式值被遵守，
  loader 拿到被 mmap 的张量时**抛错而不是往里写**）。`llama_tp_memstat()` 增 `ffn_local`/`ffn_total`/`axis`
  三个出参，新增 `llama_tp_shard_mode()`/`llama_tp_shard_note_ffn()`；`TP_MOESTAT` 增
  `shard_axis nff_shard ffn_local ffn_total`（由 loader 报，不从模型反推）。默认行为不变：`moe` 臂
  `sharded_tensors=0`、v6 臂 `shard_axis=0`。
- **新二进制上三条臂各 3 腿，闸门全过、两条轴仍互斥**：`runner a50ca0c5…`、`libllama d3720456…` 两端相同，
  `libggml-hip` 仍是 ADR-0018 附录 31 判定过的那一对。p50 ms/token：单机 GPU **4.976/4.971/4.977**
  （p99 9.858/9.893/9.701、184.6/184.6/184.8 tok/s、VRAM 4299.2 MiB）、`moe` **5.126/4.929/4.948**
  （170.9/174.9/174.9、VRAM 4299.2）、`moeshard` **6.303/6.321/6.352**（142.6/140.9/141.2、VRAM **2439.2**、
  `weights_bytes_loaded=1,950,351,360`）、`moeshard --load-mode none` 6.272（同 2439.2）、CPU 参考 8.456。
  11 条完成的腿 ids 全 `48ed5e045be53d2f`（＝单机 GPU 参考＝单机 CPU 参考）、`RANKS_AGREE=1`、
  `RANK_LOGITS_BITWISE=1`、error 0。**负结论照写**：`moe` 的 p50 略低于单机而 tok/s 低 5–7%（换二进制复现 ⇒
  是臂的性质）；`moeshard` 比 round 34 低 0.05–0.11 ms，3 腿分不开 ⇒ 只记区间。
- **`libggml-hip` 结案到 ELF 段级：同一份实现，GPU 后端解锁**：不重编，只读两端现役的两份库
  （A `85b76cd2…`/83,676,544 B、B `14f26248…`/83,676,296 B）。31 个段里 **11 个可取出内容的段逐字节相同**，
  含 `.hip_fatbin` 设备代码、`.hipFatBinSegment`、`.data.rel.ro`；`.shstrtab`/`.symtab` 取不出但段表尺寸相同，
  `.strtab` 差 126 B（即下面 ① 那七个改名符号的影子）；`.comment` **逐字符相同**（`AMD clang 24.0.0git` + `AMD LLD 24.0.0`，同 commit）；
  RUNPATH/NEEDED/SONAME 相同，**301 条内嵌绝对路径集合相同**，无调试段、无 build-id。13 个差异段只有两个成因：
  ① 七个 `std::` 算法实例的比较器类型改名（一份是 `__gnu_cxx::__ops::_Iter_less_iter`、另一份是 `std::less<void>`，
  libstdc++ 16 换的），它投影成 `.dynstr`/`.strtab`(+126 B)/`.dynsym`/`.gnu.hash`/`.rela.*` 等 8 个段，同名符号
  尺寸差 0 个；② 三个字符串只在一份里（`"Device %d: %s"`、缺 tensor cores 的告警、Pascal 提示），三处都在
  `ggml_cuda_init()` 的 `turing_devices_without_mma` 块里，而那个 vector 只在 `#if !defined(GGML_USE_HIP)` 下被填
  ⇒ HIP 构建里永不执行，一份编译器把死块连同字符串删掉（`.rodata` −256 B、`.text` −112 B）。判定与三条常设
  条件（每腿记录哈希对、解锁按构建而非永久、排查顺序）写进 ADR-0018 附录 31。
- **GPU 侧设备内存仪表 `VRAMSTAT`，R4 的省内存第一次在显存上有数**：`runner` 用
  `ggml_backend_dev_memory()`（ROCm 后端即 `hipMemGetInfo()`）在 `before_load`/`after_load`/`after_prompt`/
  `before_exit` 四个时刻打印每个设备的 free/total/used，并打 `ggml_backend_dev_get_props()` 的 name/type。
  `--ngl 99`、同模型同 prompt：`before_load` 4.0 MiB → 单机全专家 **4299.2 MiB**、TP 全专家 4299.2 MiB、
  每端半专家 **2439.2 MiB** ⇒ **−1860.0 MiB/端**，与自报的 `weights_bytes_loaded=1,950,351,360` B（1860.0 MiB）
  **差 <1 MiB**，三腿同值。`VmRSS` 三臂都在 409–416 MB（对显存没有分辨力）。同一二进制 3 腿/臂的 p50 中位
  （ms/token）：单机 **4.979**（184.2 tok/s）、TP 全专家 **4.929**（176–180）、专家维装载 **6.415**（138–142，
  p99 12.3–13.5）、CPU 参考 7.644；装载 ids 三腿全 `48ed5e045be53d2f`（＝GPU 参考＝CPU 参考）、
  `RANKS_AGREE=1`、负向对照 `800dd82c…`/`cab95a05…` 成立。**速度仍是负结果**（+28.8%，这条轴不省算力）。
- **`apply_tp.py` v7：R4 专家维装载的路由掩码修好，两个后端的 ids 闸门都过**：根因是
  `ggml_argsort_top_k()` 返回 `ggml_view_4d()`（`nb[1] = n_expert*4 = 256` B，一个 token 的 8 个槽位只隔 4 B），
  而 v6 用 `ggml_nelements()` 加线性下标去走它——5 token 的 prompt 里第 r 行读到的是 token 0 的排序位
  `[8r, 8r+8)`（写侧是 `ggml_dup_tensor()` 打包，所以只坏读侧）。v7 的 `llama_tp_shard_map()` 两侧按 `nb[]`
  寻址（`llama-graph.cpp` +69/−13 行），并加 `TP_SHARD_DBG=1` 一次性打印（`ne=8x5 nb_in=[4,256] nb_out=[4,32]`、
  两 rank 掩码逐位互补）。实测：`moeshard` GPU 3 腿 + CPU 3 腿 ids **全 `48ed5e045be53d2f`**，与单机 GPU 参考、
  单机 CPU 参考三者一致；`rel` 2.263e-02（GPU）/4.201e-02（CPU）、`RANK_LOGITS_BITWISE=1`；负向对照仍两端互不相同。
  内存那一半不变：`weights_bytes_loaded=1,950,351,360` B/端，CPU 后端 VmRSS 4,476,896 → 2,578,768 kB（−42.4%）。
  **速度是负结果**：同一二进制 GPU 上单机参考 4.976、v4 中维切片 4.947、v7 专家维装载 6.352 ms/token
  （比单机 +27.7%、比 v4 +28.4%，p99 12.6–13.1）——这条轴不省算力（8 槽位照算、一半乘 0）。ADR-0018 附录 30、`e3/artifacts/r33-gates.md`。
- **`libggml-hip` 两份的结案：一份源码、两个 libstdc++ 版本，GPU 后端解锁**：一个 tarball（`git archive HEAD`，
  sha256 `ea71b345…`、38,864,570 B）scp 到另一端并**解包前校验**，两端解到同一路径 `~/src/tp-r32`、同一行 cmake、
  `LC_ALL=C`、`-j32`（121/122 s、0 error）。CPU 侧四库逐字节相同，`libggml-hip` A `85b76cd2…` 83,676,544 B /
  B `14f26248…` 83,676,296 B（248 B）；**150 个目标文件 148 个逐字节相同**，差异只在 `ggml-cuda.cu.o` 与
  `mmq.cu.o`，而这两个 TU 的编译命令行两端**逐字节相同**。段级：`.rodata`、`.hip_fatbin`（65,172,576 B）全同，
  只有 3 个符号尺寸不同（全是 libstdc++ 内联点：`ggml_cuda_init`、`ggml_cuda_device_description`、
  `std::rotate<ggml_tensor**>`），`mmq.cu.o` 的 30 B 全在 `ggml_cuda_mmq_get_prec_env()`。根因：clang 二进制相同，
  但 A 解析 `include/c++/15`、B 解析 `include/c++/16`（B 装了 gcc-16）。运行期同一 runner 两端各用本机库：
  ids 均 `48ed5e045be53d2f`、logits 均 `c957eca747f7c90d` ⇒ 功能等价。ADR-0018 附录 28。
- **`runner --ngl 99` 上的 TP 首次测量 + 一个计时仪表修正**：`llama_context::decode()` 末尾的
  `synchronize()` 是注释掉的，GPU 后端上 `PIPE` 量的其实是提交时间（首腿 1435 tok/s）。`runner` 现在在
  计时窗口内显式 `llama_synchronize`，并打 `TIMING_SYNC on=1 ngl=N`；新增 `MEMSTAT`（读 `/proc/self/status`
  的 VmRSS/VmHWM/VmSize/VmSwap）与 `--tp-shard-experts`、`TP_MOESTAT` 新字段
  （`sharded_tensors`/`weights_bytes_loaded`/`experts_total`/`experts_local`）。
- **`apply_tp.py` v6：R4 的省内存第一步（专家维装载）**：loader 按张量名后缀登记三张专家矩阵、
  `create_tensor()` 按 `ne[2]/world` 建张量、`load_all_data()` 的四处读路径加 `tp_off`、`get_mapping_ranges()`
  按半区；`build_moe_ffn()` 用两个 CPU 侧 custom op 把全局 id 映射成本地 id、把非本地专家的权重乘 0。
  实测每端 `weights_bytes_loaded` = 1,950,351,360 B、`sharded_tensors=48`，CPU 后端 `VmRSS` 4,476,948 →
  2,578,784 kB（−42.4%）。**正确性闸门未过**（ids 与参考不符，见 `e3/artifacts/r32-gates.md` §3.3 的定位实验）。
- **预投递接收环成了默认，因为槽位现在按载荷定尺寸（`ROCE_RX_DEPTH` 默认 1 → 2）**：
  `tools/roce` 的 `RailSet::open(netdevs, blen, max_msg = 0)` 用 `max_msg` 定槽
  （`align4096(max_msg)`）、并把缓冲区**长大**到 `2 * max(blen/2, depth * slot)`——此前槽是从缓冲区
  **反推**的（`(buf_len/2)/depth`），于是 1 MiB staging + depth 2 = 256 KiB 槽，任何更大的交换都在
  `exchange2()` 里抛错；R4 唯一为正的结果（round 29：8.374 → 6.772 ms/token）因此一直挂在非默认旋钮上。
  `max_msg = 0` 保留旧规则（TP 图的载荷是 `tokens × hidden × elem`，prompt 图的 token 数在 `open()`
  时不固定）。同步修掉三处集合算子按 `buf_len/2` 分块的写法（`allreduce`/`allgather`/`alltoallv` 与
  `test.cpp` 的 bulk stream）：改按新的 `RailSet::msg_cap()`（staging 半区与已挂槽位的较小者）分块，
  否则「512 KiB allreduce + 1 MiB staging」会在修好之后继续抛错。`comm_pair` 把自身最大载荷作为
  `max_msg` 传下去。实测（`comm_pair --mode bench --bench-kib 512 --staging-mib 1`，524,288 B/方向、
  50 次 allreduce）：默认深度 2 下缓冲区 1 MiB → 2 MiB、`slot_bytes=524288`、`OP_AVG_MS 0.215`、
  p99 1,918/319 µs、rc=0；`ROCE_RX_DEPTH=1` 对照仍是 1 MiB 缓冲区、0.259 ms；`=4` 用 4 MiB 缓冲区
  同样通过。R2 闸门在新默认下重跑一次：四形 staged digest `c851900768bcad79` /
  `77fb377c9e8705e2` / `ff600f28960f4e6a` / `c47bda5e783771ba`、`graph 1fcce799edeede7a`、
  `MAX_REL_ERR 1.09441352e-07…2.35320418e-07`、alltoallv PASS——与 round 16–24 逐字节相同，即
  **改默认没有换掉任何一个字节**。端到端（无任何环境变量、olMoE q4_k_m、`--ngl 0`、`-n 16`、16 线程）：
  ids `48ed5e045be53d2f`、`RANKS_AGREE=1`、`RANK_LOGITS_BITWISE=1`、`rel=2.440e-02`、
  `TP_MOESTAT moe_sliced=32 moe_skipped=0`；负向对照仍两端互不相同（`7628d622…`/`cab95a05…`、
  `rel=8.51e-01`、`calls=0`）。同场同二进制 3 腿/臂（中位 p50 ms/token）：参考 **7.673** /
  默认环 **7.283**（p99 7.737、137.21 tok/s）/ `ROCE_RX_DEPTH=1` **9.722**（p99 12.008、111.66 tok/s）
  ⇒ 默认配置下 −0.390 ms/token（−5.1%）、+5.6% tok/s；**不替代** round 29 的 8 腿/臂 1.07 ms（3 腿/臂、
  参考腿自身跨 0.86 ms、一条 sanity 腿带 15.8 ms p99 离群）。两端 `runner c463db63d819d526`、
  `comm_pair 67279111745431ed`、`roce-test 993263c9f005edd2`、`roce-bench f7675725f2179fa2` 与
  `libllama 2ec7cbc302d9a8e0` 逐字节相同；**`libggml-hip` 仍是两份**（`2bcee880…` 83,676,560 B /
  `38fad2dd…` 83,676,304 B），全部数字在 CPU 后端（`--ngl 0`）。专家**分片**未动（每端仍持全部权重）
- **专家切片的层内误差第一次被量出来：1e-8 … 2.2e-7，端到端 2.44e-02 是路由放大的**：`apply_tp.py`
  **v5** 给 `build_moe_ffn()` 加了与注意力轴同一个层内探针（`TP_DEBUG=1` 时用**完整**专家矩阵把同一层
  再算一遍——把 `tp_moe` 翻成 `false` 让已有的 `build_experts` lambda 读全量权重，不抄第二份 GEMM 代码——
  套同样的路由权重与槽位求和，执行期比较，打印 `TP_MOE_DIFF blk=N ndiff= max_abs= scale= rel=`）；探针
  算子从 v2 起就有，所以它长出的是 `kind` 标签而不是第二个实现。实测（olMoE q4_k_m、`--ngl 0`、`-n 8`
  贪心、16 线程）：**每层相对误差 1.33e-08 … 2.24e-07**，16 层不随深度增长（层 2 绝对差最大 `7.63e-06`
  但那一层 scale 也最大 `41.6`；层 5 `1.49e-08` 对 scale `0.086`），128 行两端逐行相同；`ndiff` 约 88%
  元素——**差在最后几位，不是算错**。据此 `2.440e-02 / 2.24e-07 ≈ 1.1e5`（≈ 每层 2.1×），与 round 23 在
  注意力轴上量到的路由增益漂移同量级 ⇒ **层内是干净的，端到端漂移由路由放大造成**，判据仍是「ids +
  相对差」而不是逐字节。同二进制对照：注意力轴 64 行 `TP_DIFF` 全 `ndiff=0 / rel=0`。计时（本轮腿，跨腿
  中位 ms/token）：参考 8.026 / 默认环 7.531 / `ROCE_RX_DEPTH=2` **7.266**（p99 7.824、137.90 tok/s）/
  只算不传 6.353；方向与 round 29 一致但余量更小，**本轮不下新的速度结论**（参考腿自己就跨 7.645–8.621，
  一条环档腿带 10.1 ms 集合离群）。7 条 `moe` 腿 ids 全 `48ed5e045be53d2f`、`TP_MOESTAT moe_sliced=32
  moe_skipped=0`；负向对照仍两端互不相同（`7628d622…`/`cab95a05…`、`rel=8.51e-01`、`calls=0`）。两端重建后
  `libllama 2ec7cbc302d9a8e0` 与 `runner 1ec93cfc5c09065e` 相同、`LLAMA_ERRORS=0/WARN=0`；**`libggml-hip`
  仍是两份**（`2bcee880…` 83,676,560 B / `38fad2dd…` 83,676,304 B），本轮全部数字在 CPU 后端（`--ngl 0`）
- **R4 第一步：切专家 FFN 的中间维，双机第一次比单机快**：`apply_tp.py` **v4** 给
  `llama_tp_configure()` 加 `moe`，并在 `build_moe_ffn()` 里把 `up_exps`/`gate_exps` 切第二维、
  `down_exps` 切第一维（每端算 `n_ff/world` 个中间通道，字节偏移用 `ggml_row_size(type, lo)`，
  K-quant 下 `lo*element_size` 是错的），槽位求和之后插**一次 AllReduce(SUM)**；`llama_tp_stats()` 增
  `moe_sliced`/`moe_skipped`，`runner --tp-moe 0|1` 驱动、`TP_MOESTAT` 报告。合并 `gate_up`、专家 bias、
  host MoE cache、`moe_random_routing`、amax 还原路径**整层不切**（记 `moe_skipped`），宁可少省也不静默算错。
  两端重打补丁并重建：**`libllama 8d45a7a076a23b60` 两端相同**、`runner 1ec93cfc5c09065e`（163,144 B）
  两端逐字节相同、`LLAMA_ERRORS=0 / LLAMA_WARN=0`；**`libggml-hip` 仍是两份**（`2bcee880…` 83,676,560 B /
  `38fad2dd…` 83,676,304 B）。实测（olMoE q4_k_m、`--ngl 0`、`-n 16` 贪心、16 线程、`ROCE_MIN_RNR=1`；
  参考 8 腿、R4 环档 8 腿、其余各 4 腿，读跨腿中位，ms/token）：参考 **7.841**（p99 8.533、126.47 tok/s）、
  **R4+`ROCE_RX_DEPTH=2` 6.772**（p99 7.701、**142.95 tok/s**）、R4+默认 `ROCE_RX_DEPTH=1` 8.374、
  `--tp-no-comm`（只算不传）6.374、R3 注意力切片（环档）8.258。三条减法把账算开：`7.841 − 6.374 = 1.467 ms`
  是切一半 FFN 买到的算力（18.7%，那一臂图里 `calls=0`，与传输无关）、`6.772 − 6.374 = 0.398 ms / 16 = 24.9 µs`
  是一次集合的价、净账 **−1.069 ms/token（−13.6%）与 +13.0% tok/s**。ids 在 14 条腿里全 `48ed5e045be53d2f`、
  `RANKS_AGREE=1`、`RANK_LOGITS_BITWISE=1`；logits 与参考 `rel=2.440e-02`（同二进制上的 R3 回归仍是
  `REF_VS_CLI_BITWISE=1`），**层内差本轮没量到、明写在 `r29-gates.md` §4**；负向对照 ids `7628d6229d89f73f`、
  `RANKS_AGREE=0`、`rel=8.51e-01`、`calls=0`。**默认接收环会把 R4 变成负收益**：同切片只改
  `ROCE_RX_DEPTH`，8.374 → 6.772 ms/token；配对日志给出机制——`depth=1` 时每层 **161/207 µs**（16 层均匀、
  238/240 单边、地板 15 µs），`depth=2` 时 **20/22 µs**（方向消失、地板 5 µs）
- **`TP_STEPBUDGET` 两轮的坏仪表修好**：`ggml_comm_set_step()` 原本用 `comm->seq` 判断"本步有没有集合"，
  而 `seq` 只在 `--tp-wait-log` 分支里自增 → 不开 wait log 的腿关不掉任何一步，逐图预算恒空
  （`decode_graphs=0 / prompt_graph_us=-1`），而同一行 `TP_BUDGET calls=256` 又是对的。新增 `step_calls`
  无条件自增并改用它，R4 腿上恢复 `decode_graphs=15`
- **`--tp-stride`：把「每 token 16 次同步」变成输入轴，并量出一次图侧集合算子的价**：`apply_tp.py` v3 给
  `llama_tp_configure()` 加 `stride`，`build_attn_out_tp()` 在切分之前先决定这一层跳不跳（`il % stride != 0`
  或 `stride < 1` 时整层不切——两端各算一次完整投影，与单机**逐位相同**，图里也没有集合算子节点），
  并新增 `llama_tp_stats()` 导出**构建期**的 `sliced` / `skipped`；`runner --tp-stride K` 驱动、`TP_GRAPHSTAT` 报告。
  计数器顺带证明这个上下文**每种形状只建一次图**（`sliced+skipped = 2 形状 × 16 层 = 32`，而
  `calls = 16 次执行 × 16 节点 = 256`）——第一版打印想用两者之差当「预热那一次」并打出 `warm_calls=224`，是错的，
  在计时腿开始前已删掉。两端重新打补丁（先 `revert` 到补丁前、再 `apply` v3）并重建：
  **`libllama d11fa4318d43a79e` 两端相同**、`runner 196563b9c3c5a0e2`（163,104 B）两端逐字节相同；
  `libggml-hip` 未重建，**仍是两份二进制**（`2bcee880…` 83,676,560 B / `38fad2dd…` 83,676,304 B）。
  实测（olMoE q4_k_m、`--ngl 0`、`-n 16` 贪心、16 线程、`ROCE_RX_DEPTH=2`；参考 5 腿、其余每臂 10 腿，
  每腿 p50 的跨腿中位，ms/token）：参考 **7.671**、stride 0 **7.671**、stride 1 **8.321**、stride 2 8.229、
  stride 4 7.721；p99 中位 8.304 / 9.047 / 10.064 / 9.214 / 8.909；tok/s 中位 129.25 / 125.11 / 120.15 / 122.33 / 123.88。
  ⇒ **一次图侧集合算子的关键路径价 ≈ 40 µs**（stride 1 − stride 0 = **+0.649 ms / 16 次**；下四分位口径 13 µs，
  故区间 13–41 µs）；**stride 0 与单机无法区分、logits 逐字节相同** ⇒ R3 的全部墙钟代价就在这些集合算子上，
  切片+掩码的图侧构造 ≈ 0。配对（每档 3–4 腿，节点成本取两端较大值）decode 图等待合计中位 650 / 290 / 192 µs，
  与 +0.649 ms 同量级 ⇒ **这份等待没有被算力掩盖**。40 条腿 ids 全 `48ed5e045be53d2f`、`RANKS_AGREE=1`、
  `RANK_LOGITS_BITWISE=1`、`REF_VS_CLI_BITWISE=1`；负向对照（`--tp-no-comm`）仍必须错且确实错：
  A 全 `616`（`0488b09024c2de03`）/B `d0b79eb00cfab0b2`、`RANKS_AGREE=0`、`calls=0`。
  **一条留档的自我否证**：第一条 stride 2 配对腿给出 90 µs/节点、图合计 728 µs（节点减半而总等待不变），
  读起来像「等待守恒、减少次数无用」；两次重复（22/25 µs、178/187 µs）不复现，该读法撤回。
  R4 的预算因此可算：每层多一次集合 ≈ 40 µs，而两端各算一半 MoE 可省 ~150 µs/层量级（算术：7,671 µs / 16 层 ≈ 480 µs/层）
  ——margin 足够，与 R3（只切 6.2% 的 `wo`，永远还不回 16 × 40 µs）相反
- **预投递接收环（`ROCE_RX_DEPTH`，默认 1 = 旧行为）与地板探针（`--tp-probe`）**：`tools/roce` 在
  `handshake()`/`recover()` 之后给每个在线的 rail 预挂 `depth` 个 RECV（槽在 `buf_len/2 + slot*slot_bytes`），
  `exchange2()` 消费一个槽、拷到调用方的 `off_recv`、返回前把该槽补挂，于是对端迟到时总有一个 RECV 挂着。
  两条保护：载荷超出槽就**显式抛错**（不悄悄退回单 RECV 路径——混用时 CQ 里会留着没人消费的 RECV，载荷会落进
  没人读的槽），以及完成事件的 `wr_id` 必须等于期望槽号（交换序列分叉当场失败）。
  同轮新增 `ExchPhases`（一次交换拆成 post / 第一笔完成 / 第二笔完成 / 拷出，并记**第一笔是 SEND 还是 RECV**）
  与 `runner --tp-probe N --tp-probe-bytes --tp-probe-delays`：无图、无模型、无线程池地反复调用**图节点用的同一个**
  `roce::allgather()`，`delays` 让 rank 1 每次忙等 L µs。实测（200 次，两 rank 同参数，µs p50/p99）：同步地板
  **18 / 1296**（相位 post 0、第一笔完成 16、第二笔 1、拷出 0；第一笔是 RECV 的 177/200）⇒ **16–18 µs 是真传输**；
  对端迟 5 µs → 21 / **2112**、迟 10 µs → **2093**（接收方没挂 RECV → RNR NAK → 重试出 200 µs 自旋窗 →
  `sleep_us(50)` 的 ~2 ms slack）；`ROCE_RX_DEPTH=2` 下同样两点是 20 / **22** 与 **26 / 31**，最小值 17 → 3 µs。
  真图（olMoE q4_k_m、`--ngl 0`、`-n 16`、16 线程，每臂三腿）：集合时间总和（cli+srv，16 图）
  43,158 / 86,149 / 26,653 → **18,543 / 19,211 / 19,349 µs**、每节点最大 3136 → 427 µs、2 ms 级离群消失，
  但 p50/token 8.075 vs 8.374 ms、tok/s 112.6 vs 115.8 **方向相反 ⇒ 中位无可判定变化**（单腿分辨率不够）。
  配对每节点均值 139 → 135 µs 而地板 16 µs ⇒ **8 倍差额在图侧到达差**。六腿 ids 全 `48ed5e045be53d2f`、
  logits 逐字节同参考；负向对照仍 A 全 `616`/B `d0b79eb0…`。默认值保持 1：`comm_pair`/`bench` 有 512 KiB 载荷，
  1 MiB staging 下槽只有 256 KiB，尺寸规则想清楚之前不把它设成默认
- **集合算子的到达侧口径（`entry_us` + `TP_STEPBUDGET`）**：`--tp-wait-log` 的行从 5 列变 6 列
  （`step seq tag bytes us entry_us`），`entry_us` 是从**本 rank 自己的 step origin**到该集合算子入口的微秒数
  （origin 在 `ggml_comm_set_step()` 打戳，即图构建之前）。有了它，`u_a−u_b = (S_b−S_a)+(e_b−e_a)` 里的
  未知起点差在相邻节点的**差**中消掉：`Δ(u_a−u_b) = cadence_b − cadence_a`，即两个集合算子之间两端各算了多久，
  **不需要对齐两端时钟**。新增 `ggml_comm_step_budget()` 与收尾的 **`TP_STEPBUDGET`** 行（每张图一个样本、
  prompt 图单列），修掉 round 25 的 `coll_us_per_graph` 把 prompt 图平均进去的口径差；补 `set_step(-1)` 让最后一张
  图也被关闭（否则每步表少一个样本）。实测（16 线程、`-n 16`、两腿 240 对）：`CADENCE_DIFF` 中位 **0 / 1 µs**、
  p10/p90 ∓7–12 µs ⇒ **两端层间算力相同**；signed skew 方向腿间翻转（rank 0 在等的占比 16% / 59% / 77%，
  慢对 `a_late:b_late` 14:13 → 12:92 → 84:7）⇒ **不存在稳定的 rank 偏置**；按节点索引，**每图第一个集合算子**
  是 150 / 84 µs，其余 15 个是 20–21 µs，且两端 `ENTRY0` 差 ≤6 µs（对称）。
  **据此撤回** round 25 提的「`wo` 45/55 非对称切分」：没有偏置可补，且杠杆上限 ≈1.7 µs/层（`wo` 占每层 MAC 6.2%，
  1 个 head = 它的 6.25%），对不上 4–8 µs 的 skew 中位。成本模型闭合：参考 131.5 tok/s（p50 7.582）vs TP
  118.6（8.020）= **+438 µs/token**，而中位 decode 图的集合合计 479/583 µs、`150 + 15×21 = 465 µs` 同量级。
  四条腿 ids `48ed5e045be53d2f`、`RANKS_AGREE=1`、`RANK_LOGITS_BITWISE=1`、`REF_VS_CLI_BITWISE=1`；
  `--tp-no-comm` 仍 A 全 `616`/B `d0b79eb0…`、`RANKS_AGREE=0`。fork 未动（`libllama d9aa537649f19ccc`）
- **集合算子的逐次调用配对（`--tp-wait-log`）**：`tools/runner/comm_op.{h,cpp}` 让每个集合算子写一行
  `step seq tag bytes us`（`step` 在每张图前设，`seq` 图内从 0 记），`runner` 新增 `--tp-wait-log FILE`
  与收尾的 **`TP_BUDGET`** 行；`ggml_comm_set_step()` / `ggml_comm_total_us()` / `ggml_comm_sum_us()` 让预算由程序自己算。
  两个 rank 跑同一张图，所以 `(step, seq)` 在两端指同一个节点——这是单端 p50/p99 给不出的东西。
  实测（256 对/腿）：快腿 floor 21 µs、skew 中位 **3 µs**、慢对 20/256；慢腿 floor 31 µs、skew 中位 **13 µs**、
  慢对 **114/256 其中 113 个是 rank 0 在等 rank 1**；4 线程 skew 中位 84 µs（72 vs 17 同向）。
  `ROCE_LAT_HIST=1` 把 200 µs 定位在 CQE 等待侧（`exch_pre` 256/257 在 0–2 µs，主机侧发起不贵）。
  结论改写 round 24 的算式：`每 token = Σ16 [RTT + |rank0 到点 − rank1 到点|]`，RTT≈21 µs，进度差是 3–84 µs 的**变量**。
  8 个腿（含 1/4 线程）ids `48ed5e045be53d2f`、logits 与单机参考**逐字节相同**，说明加日志没动数值。`e3/artifacts/r25-gates.md`
- **真 AllGather 取代「掩码 AllReduce」**：`tools/runner/comm_op.{h,cpp}` 新增 `ggml_comm_allgather_tagged()`——
  线上只走本 rank 的那块（`nbytes/world`），对方的块回来，结果是按 rank 顺序的拼接，与掩码求和**同一个张量、一半的字节**。
  `--tp-comm auto|allreduce|allgather`（`auto` 跟切分轴，所以 `--tp-split output` 现在就是"输出通道 + gather"）；
  新增 `--tp-warmup N`（默认 1）与 `--tp-warmup-poll-ms N`（默认 500）。**fork 一行没动**：两端仍链 `libllama d9aa537649f19ccc`，
  下面的差异全部在 runner 侧。同一二进制、同一张图实测：`COMM_OPS` 由 256 次 / **2,621,440 B** 变成 256 次 / **1,310,720 B**，
  集合算子 p50 21–25 µs，ids `48ed5e045be53d2f`、logits 3,219,456 B 与单机参考**逐字节相同**，`TP_DEBUG` 256 行仍全 `ndiff=0`。
- **进图前的暖机**：round 23 的 3/15 abort（首次集合算子 17–93 ms vs 100 ms 判死阈值）现在在**图外**付掉——
  一次 4 KiB 真集合算子，只在那一次把 deadline 放宽到 500 ms，做完立刻恢复 100 ms（坏 rail 判据不变）。
  暖机开 **11 次**两机运行：图内 `COMM_ALL max_us` 全在 100 ms 以下（412/454/470/503/4,535…），暖机自身
  rank0 36–675 µs、rank1 7,434–54,355 µs；暖机关 **7 次**：图内首发 6/7 次在 **10,767–46,342 µs**（一次 719/1,024）。
  11 次与 7 次都没 abort，但 20% 的基线在 7 次里本来就有一半概率不撞 → 只能说"首发代价被搬出了判死窗口"，不能说"abort 率降到 0"。
- **判据钉死**：R3 的验收从"ids 在 fp16 容差内（9/16 还算 10/16）"改成三条硬口径——`--logits-out` 与单机参考**逐字节相同**、
  `TP_DEBUG` 每行 `ndiff=0`、两条负向对照（`--tp-no-comm` 与参考及彼此都不同、`--tp-no-slice` 与参考逐字节相同）。口径写进 ADR-0018 附录 20。
- **代价是"往返次数 × 长尾"，不是字节数**：`COMM_STAT` 每次调用 p50 21–30 µs、**p99 250–430 µs**；
  按 p50 算每 token 16 次只有 0.34–0.40 ms，但把 16 个 tag 的 `avg_us × calls` 汇总（除以 15 步）是 **1.3–2.2 ms/token**，
  与实测丢掉的 1.1–2.5 ms/token 同量级（`e3/state/r24-comm-budget.txt`）。这也解释了为什么**字节减半没有任何墙钟收益**：
  allgather 6 次 104.3–119.4 tok/s vs 掩码 3 次 101.2–114.9，区间重叠。下一步因此不是"再切多点"，而是让集合算子不再每层占一次串行往返。
- **为什么步长还是没变快（算术 + 分布）**：`e3/scripts/r24_gguf_meta.py` 读 olMoE 自己的元数据（`block_count=16`、
  `embedding_length=2048`、`head_count=16`、`head_count_kv=16`、`expert_count=64`、`expert_used_count=8`、`feed_forward_length=1024`），
  每 token 每层算账：QKV 12.58M MAC（18.7%）、`wo` 4.19M（**6.2%**）、注意力打分 0.09M、路由 0.13M、8/64 个专家 50.33M（**74.8%**）→
  注意力整块 **24.9%**、MoE **75.0%**。切 `wo` 上限 3.1%（0.24 ms/token），抵不过 1.3–2.2 ms 的集合开销；
  实测两端 **9 次** TP 运行 101.2–119.4 tok/s（p50 7.99–10.80 ms）对 **4 次**单机参考 126.0–129.8（p50 7.620–7.677）——
  **最好的一次 TP 仍低于最差的一次参考**，即 −5% 到 −21%，不再写"持平"。速度的 3/4 在 MoE 上，属 R4。
- **一条自己的负结果**：第一版 AllGather 把 rank 块当成"缓冲区的连续一半"（实际是**每行的列段**），
  结果 ids `513bf76d4d283260`、logits 与参考从第 1 字节就不同，而 `RANKS_AGREE=1`/`RANK_LOGITS_BITWISE=1` ——
  两 rank 逐位一致却是错的，正是 ADR-0018 附录 8 那个坑在新代码里的复现；只有"与单机参考逐字节比"能抓住它。
  `e3/artifacts/r24-gates.md`
- **切分轴决定 ids 能不能活下来**：`llama_tp_configure()` 增加 `mode`，`wo` 有两条 head 形状的轴，二者**不数值等价**。
  mode 1（`--tp-split output`）按 **hidden 维的 head** 切输出通道：每个输出通道由一个 rank 用全部 n 个输入、
  同一份权重、同一个 kernel 算完整点积，所以**没有任何点积被重新结合**；集合算子用「掩码 AllReduce」表达 AllGather
  （本 rank 填自己的块、别处填零，`x + 0 == x` 精确），复用了已验证的算子，不加新协议。
  新增 `--tp-no-slice`：transport 连上、图不动（hook 收到 world=1），把"管道"和"切分"分成两次实验。
- **判据过了，而且比 fp16 更强**：两端 `runner` `1c299093…` / `libllama` `d9aa5376…` 逐字节相同，olMoE、`--ngl 0`、
  `-n 16` 贪心、`ROCE_MIN_RNR=1`。mode 1：`TP_DEBUG` 的 256 行**全部 `ndiff=0`、rel=0**，logits 转储与单机参考
  **逐字节相同**（3,219,456 B），ids `48ed5e045be53d2f` **16/16 与参考一致**，路由决策 188/188 全同。
  同一轮同一二进制的 mode 0：rel 最大 4.798e-07、logits 从第 1 字节就不同、ids 只对 9/16。
  **负向对照**：mode 1 关通信两端各自给出不同的错答案（`0488b09024c2de03` / `d0b79eb00cfab0b2`，`COMM_OPS calls=0`）；
  `--tp-no-slice` 两端 ids 与 logits 与参考逐字节相同（管道无罪）。
- **round 22 的机制推论被否证**：`MOE_TRACE` 现在多一个 `step`（ubatch 序号），决策按 `(step, layer, token_pos)` 建键。
  重做后（`-n 8`，188 条可比决策）：**专家集合不同只有 5 条**，首条在 `(step 5, layer 15, pos 9)`；仅顺序不同的是 30 条
  （首条 `(step 0, layer 15, pos 4)`，专家 45/7 互换，权重 0.045170 / 0.044314）。层 0 的路由**没有任何变化**。
  gate 权重漂移按层单调长大：l0–l1 1.0e-06 → l2 7.2e-05 → l3 6.1e-04 → l4–l15 2e-03…6e-03，最终 logits 2e-02 相对差。
  也就是**连续放大**，不是"layer 0 的一次 argmax 被 1e-7 翻掉"；旧的「316 条里 132 条不同」是旧键跨步混比的产物。
- **一条 rail 超时是 deadline 撞上首次集合算子的暖机**：本轮 15 次两机运行里 3 次 abort
  （`completion timeout on rail enp101s0d1`）。已完成的运行里 `COMM_ALL max_us=93,089`（run 首调用 `blk.0.attn_tp`，
  另有 39,273 / 17,446 µs），而 `poll_slice_ns` 是 100,000 µs；`--tp-poll-ms 500` 下同一命令通过（125.6 tok/s、
  p50/p99 7.900/8.761 ms，ids 与 logits 仍是参考值）。`allreduce_cb()` 现会先打
  `COMM_FAIL tag=… bytes=… polls_us=…`，让下一次发生能指到层。默认值仍留 100 ms（round 12 的坏 rail 判据）。
- **代价照实写**：mode 1 每 token 16 次集合算子、每次 8,192 B（同一层是 mode 0 的 2 倍，因为掩码 gather 发送整张量），
  `COMM_ALL` p50 22–25 µs ≈ 7.9 ms 步长的 4–5%；但步长没变快：同一二进制 mode 1 的 91.3 / 110.0 / 125.6 tok/s，
  参考 127.1，mode 0 88.8 → 只能说"最好一次与单机持平，三次里两次更慢"，且 CPU 流水线的run间方差与待测效应同量级。
  QKV 与整层注意力/MoE 仍两端各算一遍，这是只切 `wo` 的已知代价。`e3/artifacts/r23-gates.md`、ADR-0018 附录 19。- **R3 的图侧第一次落地**：fork 的 `build_attn_out_tp()` 取代 7 个 `build_attn` 变体里的注意力**输出投影**
  ——按 head 取 `wo` 的行段（rank r = 第 `[r·n/w, (r+1)·n/w)` 行，olMoE 上是 1024 行 = 8 头），
  乘出部分和，注意力输出后插 **AllReduce(SUM)**；libllama 不依赖 `tools/roce`，
  `llama_tp_configure(world, rank, no_comm, fn, user)` 把集合算子交给调用方，
  `world<=1` 或无 hook 时该函数**字面等于** `build_lora_mm()`，所以单机参考与 TP 跑的是同一个二进制、
  同一条代码路径。补丁工具 `tools/runner/tp-r3/apply_tp.py`（锚点式、幂等、`check/revert/diff`）。
- `tools/runner/runner.cpp`：`--tp-world/--tp-rank/--tp-role/--tp-peer/--tp-port/--tp-devs/
  --tp-staging-mib/--tp-poll-ms/--tp-no-comm`，起 RailSet → 装 hook → 照常 decode；两个 rank 各自贪心采样
  （allreduce 后两端逐位相同，故不需要广播 token）。另加 `--logits-out`（每步 50304 维 f32）、
  `--timing`（每步 `top1/top2/margin` 与 `PIPE` 行），二者默认关，R1 的 stdout 不变。
  `TP_DEBUG=1` 时图里额外算一次**未切分**投影并在执行期比较，打 `TP_DIFF`。
- **实测（两端同一 `runner` `e9e939c9…`、同一 `libllama` `6ee9a205…`、olMoE `q4_k_m`、`--ngl 0`、
  `ROCE_MIN_RNR=1`、`-n 16` 贪心）**：单机 `48ed5e045be53d2f`、125.4 tok/s、p50/p99 7.640/9.349 ms；
  TP=2 `81adc6af9ac83e56`、118.2 tok/s、8.122/10.464 ms、**256 次集合算子 / 2,621,440 B**
  （= 16 层 × (40,960 首轮 + 15×8,192)，逐字节对上）；两端 ids 与 `TEXT_FNV64` 相同。
  **负向对照**（`--tp-no-comm`）两端各自 `d6cb76aa…`/`612f4095…`，既不同于参考也不互相相同。
  **判据未过**：ids 只对前 9/16，第 10 个在 margin 0.0654 的近平局上翻转。
- **分层的数是对的**：`TP_DEBUG` 的 256 行（16 层 × 16 次执行）里，切分+AllReduce 与未切分投影的相对差
  在 **4.4e-09 – 4.8e-07**，比 fp16 容差（4.9e-04）低三个数量级；而端到端 logits 的中位差在 step 0 就有
  **3.9e-02**（50,304 个 logit 里 49,645 个 >1e-3）。两者同时成立只能靠一个**离散**环节被 1e-7 扰动翻掉
  （MoE 路由 argmax 最可疑），但该推论**未证明**：`MOE_TRACE` 对拍（316 条共同决策 132 条不同，首个在
  layer 0 / token_pos 14、权重差 0.0189）**不可采信**，因为 `token_pos` 每次图执行都从 0 重来、
  `(layer, token_pos)` 键跨步互相覆盖。round 23 第一件事是按 step 建键重做（`-n 1` 只跑一次 decode）。
  `e3/artifacts/r22-gates.md`、ADR-0018 附录 18。
- **Phase 0 一轮收束**：两端 `git archive HEAD`（`79c69f4b…`）到树外 `~/src/tp-clean` + `e3/patch/moe-trace`，
  同一套 cmake 选项 `-j32` 重建 → `libllama`(`922da328…`)、`libggml`(`10188c27…`)、`libggml-base`
  (`9cfc6845…`)、`libggml-cpu`(`4e3c2ed7…`)、`libggml-rpc`(`125eb046…`)、`llama-completion`(`f9b1ed32…`)
  **两端逐字节相同**；`libggml-hip` 仍差 **256 B**（83,676,560 vs 83,676,304）、`llama-cli` 差 179,616 B。
  **新证据**：同一台机重复构建（touch 一个 `.cu` 重编 / 连续两次重链）**逐字节稳定**，且干净构建复现了
  round 21 记录的部署体积（1,362,584 / 1,542,200）→ 残余差异是**机器绑定**，不是构建历史。差异分布
  `.dynstr −126 / .rodata −240 / .text −112 / .gcc_except_table −16 / .eh_frame −8`，`.hip_fatbin` 大小相同、
  符号数 20644 相同、`.comment` 相同、无主机名字符串；原因仍未定位。另记 patch 套件缺口：
  `apply_moe_trace.py` 不会安放它 `#include` 的 `src/llama-moe-trace.h`，干净树第一次构建即
  `fatal error: llama-moe-trace.h: No such file or directory`。`e3/state/r22-phase0-hashes.txt`。
- ADR-0018 **附录 17**（R3 的开始线从五节散落的句子变成一张可检查的清单）：把两端的构建底座一次取全，
  结果发现**CPU 侧是一份构建、加速器侧不是**——`libllama`/`libggml`/`libggml-base`/`libggml-cpu` 与
  R1 的对照物 `llama-completion`（`19a02531…`）两端逐字节相同，而 `libggml-hip.so.1.0.0` 两端差 **408 B**
  （85,997,472 vs 85,997,064，`0be4f673…` vs `2d57b80f…`）、`llama-cli` 差 180 KB（编译器串与拍到的 CMake
  项相同，原因未查）。因此"两端同一个二进制"只对 `comm_pair`（`e550f11f…`）、`runner`（`f99c9513…`）
  和 CPU 库成立；TP=2 的加速比是在两份略有不同的加速器库之间量的，且跨机 accel digest 相等**又一次**
  不能当选正确性判据。附录 17 同时把 R3 的六类前置写成"命令 + 期望输出"：树基线、打点口径、
  账目禁忌（不许把阶段 p50 相加）、正确性判据（单机 CPU 参考 + 负向对照翻退出码）、工程约束
  （`poll_slice` 100 ms、A 非 root 8 MiB 锁页、`min_rnr_timer` 编译期 12 / 运行期 `ROCE_MIN_RNR=1`）、
  以及已知开口（rank 0 每层 15–23 ms 首次调用、慢峰占比不可跨腿比）。`e3/artifacts/r21-gates.md`。
- `e3/scripts/r21_offcheck.py` 与 `e3/state/r21-*`：本轮 12 个日志的"默认关"机器检查（0 条 `COMM_SLOW`
  行、5 处 `COMM_STAT` 字段表与 round 20 同名日志逐项相同，`RESULT PASS`）、R1 第 9 次运行
  （`eee3ff50…4b85`、120 B、run1==run2、32/32、CLI 多 2 换行）、R2 staged 四形状 20/20 检查
  （digest 与四个 `MAX_REL_ERR` 八格与 round 16–20 逐字节相同）、`graph` `1fcce799edeede7a`、
  `alltoallv` `A2AV_VERIFY PASS`、D2H 五档（1 MiB 35 µs / 29.96 GB/s、16 MiB 587 µs / 28.58 GB/s）、
  树基线只读复验（B 端 14 个改动文件里 13 SAME、`transport.cpp` 是唯一 DIFF；A 端 15 个里 13 SAME，
  多的一条是 ` D build-xcframework.sh`——"13/14 SAME"只对 B 成立）、第 11 次固态只读盘点（仍不在机器上，
  未 mount、未格式化）与收盘检查（`PORTS none`、三进程全空、四 rail up）。
- `tools/runner/comm_op.{h,cpp}`：慢峰普查**拆成两档 + 每 tag 首次调用单列**（`COMM_SLOW_OUT_US=<µs>`，
  默认 3000；仍是 `COMM_SLOW_US` 打开才有输出）。每个 tag 多记 `first_calls`/`first_us`，
  慢峰按 `threshold ≤ us < out` 与 `us ≥ out` 分成 `peak`/`out`（边缘钳到严格大于阈值，故 `peak + out == slow`
  恒成立），`COMM_SLOW_ALL` 多一个 `first_slow_tags`。`slow_calls` 语义**不变**（仍含首次调用，与 round 19
  的 45 可直接对比），要报的是 `slow_ex_first = slow - (first_us ≥ threshold)`。默认关、`COMM_STAT` 字段表
  一个不变——本轮用机器检查（10 个日志 0 条 `COMM_SLOW` 行、3 处字段表与 round 19 同名日志相同）而不是声明。
  **实测（staged 512×16384×256、65,536 B/rank、101 次、阈值 500 µs）**：默认 timer 12 → `slow` 62 与 51
  （两次），`first_us` 在 rank 0 上是 **22667 / 15129 / 1487 / 16904 µs**、在 rank 1 上只有
  814 / 1176 / 472 / 145 µs，
  扣掉首次后两端相等（61=61、50=50）；`ROCE_MIN_RNR=1` → rank 0 的 1 次 **就是**那次 16904 µs 的首次调用，
  扣掉后 0/0；把 `COMM_SLOW_OUT_US` 挪到 1000 时同一批调用从 `peak` 换到 `out`（61·1 → 0·62）。
  **负结果**：同一形状同一天同一二进制，`slow` 是 45（round 19）/ 51 / 62 三个值——比例不可跨腿比较，
  能当证据的是"同一次运行两端报同一个数"与"换 timer 档位就掉到 0–1"。`e3/artifacts/r20-gates.md` §4、
  ADR-0018 附录 16。
- `e3/scripts/r20_build.sh` / `r20_offcheck.py` / `r20_c1.cmd` / `r20_c12out.cmd` 与 `e3/state/r20-*`：
  两端构建（`BUILD_RC=0`、errors=0 warnings=0、二进制 `e550f11f…` 152,816 B 两端逐字节相同）、
  "默认关"的机器检查、两条普查腿、第 10 次固态只读盘点（仍不在机器上）与收盘检查。
- `tools/runner/comm_op.{h,cpp}`：集合算子的**慢峰计数**（`COMM_SLOW_US=<µs>` 打开，默认关）。每个 tag 多记
  `slow_calls` / `slow_total_us`（计数器，不受样本上限影响），`ggml_comm_report()` 只在打开时多打一行
  per-tag `COMM_SLOW` 与一行 `COMM_SLOW_ALL`（`calls` / `slow` / `slow_pct` / `slow_total_us` /
  `threshold_us`）；关着时 `COMM_STAT` 那行一个字符没变，也不出现新行。用途是 round 17/18 留下的那条缺口：
  p50/p99 能说"分布是双峰的"，说不出"这一层 100 次里有多少次落在慢峰"，而 R3 的每层预算要的是后者。
  **实测（staged 512×16384×256、65,536 B/rank、`--iters 100`、阈值 500 µs、两端同一组环境变量）**：
  默认 `min_rnr_timer=12`（0.64 ms）→ **两端都报 45/101 = 44.6%**（同一批调用两端都慢，是 round 18
  "慢峰是在等对端那条报文"的计数形态），comm p50 50 µs / p99 2346·2344 / mean 1015·848 µs；
  `ROCE_MIN_RNR=1` → **0/101 与 1/101**、p99 286·462、mean 123·191；再加 `ROCE_SPIN_US=500`/`1000` →
  2·1 / 1·0。默认档的时间几乎全在慢峰里：45 次慢调用合计 100,123 / 83,357 µs，而 101 次总时间
  102,525 / 85,688 µs（**97.7% / 97.3%**）。
  **R3 的默认档因此定成"采纳 timer、不采纳自旋"**：`ROCE_MIN_RNR=1` + 自旋保持 200 µs。1 MiB 热循环里
  `ROCE_SPIN_US` 的 1.246 → 2.423 GB/s **不能搬到流水线**——staged 形状上 500/1000 µs 的 mean 282·137 /
  199·117 µs 落在离群单点噪声里、没有方向性收益，代价是空烧 CPU。编译期默认**不动**（`min_rnr_timer`
  仍是 12）：0.01 ms 安全的前提是本部署 `rnr_retry=7`（IBTA = 无限重试），换部署要重验。
  `e3/artifacts/r19-gates.md` §2/§3/§4、ADR-0018 附录 15。
- `e3/scripts/r19_{ssd,build,close,rs_srv,rs_cli,rs_stop}.sh` 与 `e3/state/r19-*`：第 9 次固态只读盘点
  （仍不在机器上：非 NVMe 块设备 0 个、`/mnt/e3-ssd` 未建、未 mount 未格式化）、部署与收盘检查，
  以及互换角色的那对腿（B 当 client、A 当 server，全部按 PID 起停）。
- `tools/roce/lat.{h,cpp}`：集合算子的**配对时间戳**（`ROCE_LAT_HIST=1` 打开，默认关；每次调用记
  `exch_pre` / `exch_send` / `exch_recv` / `exch_all`，并打印直方图、逐次序列与两次完成的 opcode 顺序），
  `verbs.cpp` 的 `ROCE_MIN_RNR`（默认 12 = 原常量）与 `ROCE_RNR_RETRY`（默认 7 = 原常量），
  `e3/scripts/r18_build.sh` / `r18_counters.py`，以及 `e3/artifacts/r18-gates.md`。
  结论：round 17 那条 ~2 ms 慢峰**定位到 RNR 重试路径**——`exch_pre`（进入集合算子 → SEND 已下到 QP）
  p50 **0.1 µs**、max 3.4 µs，延迟全部落在"等对端那条报文"上（同一笔事件两端都报 ~2.2 ms）；同一二进制、
  同一分钟只改接收侧 `min_rnr_timer`，慢峰按比例移动 **1.4–2.4 ms（12 = 0.64 ms）→ 0.45–0.78 ms
  （9 = 0.24 ms）→ 消失、剩 ≤0.45 ms（1 = 0.01 ms）**，`COMM_STAT` 均值从 876–1471 µs 降到 119–734 µs，
  而 `Z_FNV64`、`ZREF_FNV64` 与 fp16 判据都不变（每档各跑两次）。负结果一并记下：一腿前后 42 个 mlx4
  端口计数器只有流量计数在动、错误计数全 0，RNR 重试在 sysfs 里看不到；"对端 NIC 还没取到 RECV WQE"
  与"两端进入偏移"这两者本轮的仪器分不开（要分需要跨机时钟同步，没做）。同一条结论在 1 MiB 热循环上也成立：
  `bench`（200 次背靠背）p50 几乎不动（439 → 427 µs），但 `mean` 848 → 443 µs、`p99` 2679 → 479 µs，
  `GB/s`（payload / 均摊墙钟）**1.246 → 2.423**（两个旋钮：`ROCE_MIN_RNR=1` 去掉 0.64 ms 台阶，
  `ROCE_SPIN_US=2000` 去掉 `poll_one` 里 50 µs `nanosleep` 的 1–2 ms 台阶）；后者的代价是每次等待最多
  自旋 2 ms，R3 该先量出每层主机工作时间再定档。`--mode survive`（20000 次 + 中途真拔 rail）在
  `ROCE_MIN_RNR=1` 下重跑也 PASS：`retries=1`、`checked=401 fails=0`、`max_ms=102.433`（= `poll_slice`）、
  `rails_up=1`。
- `tools/runner/comm_pair.cpp` 的四个诊断开关（`--cpu-threads` / `--pre-d2h-us` / `--first-probe` /
  `--double-comm`）、`tools/roce/rail.cpp` 的 `ROCE_SPIN_US`（默认 200 µs = 原常量，钳位 [0, 2 s]），
  `e3/scripts/r17_matrix.py` / `r17_spin.py` / `r17_double.py` 三条驱动，以及 `r2_gate.py` 的
  `--wrap` / `--env` / `--expect-fail`（同一二进制、不同进程环境，不改被跑的二进制）。
  `e3/artifacts/r17-gates.md` 收全部 20 条腿的数字与口径：**round 16 那条"GPU 计算把集合算子拖慢 40 倍"
  的结论要改**——64 KiB 集合算子是双峰（快峰 35–50 µs、慢峰 2048–2470 µs），慢峰占比在 5%–50% 之间摆动，
  同一小时、同一二进制，p50 从 34 µs 到 1663 µs（49×）；慢峰**与 GPU 无关**（`--skip-compute` 与
  "任何 accel 工作之前"的 pre-probe 都有）、**与让出路径无关**（`ROCE_SPIN_US=20000` 让 `sleep_us(50)`
  分支进不去，慢峰仍在）、与核数 / `HSA_ENABLE_INTERRUPT` / `GPU_MAX_HW_QUEUES` / CPU 池都无关；
  它跟"离开传输循环多久"相关（背靠背 200 次 p99 只有 51 µs，隔约 300 µs 再来就是 2.1 ms），
  `--double-comm` 把它钉在"主机工作之后第一次回到传输路径"的那一次上（紧接着重做是 34 µs）。
  另含 R3 前置的复验：`llama-k1` 的 13/14 个已跟踪文件与 round 12 备份逐字节相同（只有 round 15 有意
  替换的 `transport.cpp` 不同，A 另有一条 ` D build-xcframework.sh`，不在任何构建 target 里），
  以及新的差备份 `.pre-r3b`（两端 `git apply --check --reverse` rc=0、解包回比 9 条目 0 不符）。
- `docs/decisions/0018-multirail-roce-transport.md` 附录 13：把上面的否证清单、"离开传输循环"这条相关性、
  `--double-comm` 的定位实验，以及**对 R3 现在生效的约束**（集合算子必须报 {快峰, 慢峰, 慢峰占比, mean, p99}，
  单个 p50 不可采信；判据仍是单机 CPU 参考）写成决策记录。
- `e3/scripts/r15_deploy.sh` / `r15_matrix.py` / `r15_aggregate.py` / `r15_recon.sh`：分条默认的两端部署
  （stage sha 校验 → 不覆盖已有备份 → 安装 → 重建 → 打印前后 sha）、每腿重启 server 的字节闸门驱动
  （30 腿默认 + 5 腿 `GGML_RPC_NO_STRIPE=1` + 3 腿真拔 rail，带 HCA 计数器前后差与两端 digest）、
  按 multiplicity 聚合的跨构建 digest 对比，以及只读盘点（`lsblk`/`blkid`/`lsusb`/挂载/进程/端口）。
- `e3/artifacts/r15-gates.md`：本轮全部数字与口径——分条改默认的部署与 38 腿字节闸门、跨构建 digest 相等、
  "默认真的开着"的计数器对照、R1（`eee3ff50…4b85`）与 R2（`Z_FNV64 1fcce799edeede7a`、
  `1.09441352e-07`、`PASS`）第四次复验、1 MiB D2H 35 µs、固态第 5 次只读盘点、G12 仍缺片，
  以及 R3/R4 下一轮的前置条件。
- `e3/scripts/r14_put.py` / `r14_g10_verify.sh`：把 83.6 GB 的分片模型搬过去并**当场对账**的传输器
  （SFTP，先写 `.incoming-<name>` 再原子改名，远端已完整的文件直接跳过）。用它补齐 G10 缺的
  **UD-IQ3_XXS**：4 片 83,626,438,426 B，逐片 sha256 与源侧下载清单（`.done`）**四片全等**，
  逐片 E0 闸门 **4/4 PASS**，张量账 1210+13+1 = **1224 = `split.tensors.count`**（`qwen4exp`、
  `file_type=23`、`split.count=4`）。字节算术交叉验证：源目录含 4 个 71 B 的 `.done` 共
  83,626,438,710 B，到达 4 片 83,626,438,426 B，差恰好 284 B。实测 125.2–126.8 MB/s（≈1 Gb/s，
  **不是 rail**：rail 只在两台 395 之间，Windows 不在这条链上）。
- `e3/scripts/r14_rpc_base.sh` / `r14_rpc_probe_build.sh` / `r14_rpc_bw.cpp`：G7 的"协议层"基线。
  用 `git archive HEAD` 开一棵 scratch 树（不建 worktree、不动部署树）只编 `ggml-rpc-server`，
  再链同一棵树的小探针逐尺寸计一次同步 `tensor_set`/`tensor_get`。第一次测到
  **RPC 协议本身**：1 MiB RDMA SET/GET = 341/375 µs（3.07/2.80 GB/s = 24.6/22.4 Gb/s，
  比 round 10 裸 RDMA 26.89 Gb/s 只贵约 **9%**），TCP GET 1 MiB = 734 µs（1.43 GB/s），
  8 MiB 内 `data_ok=1` 全过。两条必须记住的口径：**"干净构建"不等于 TCP**（HEAD 的 transport
  本来就会自协商 RDMA，要 TCP 得 `GGML_RPC_NO_RDMA=1`，服务端会打
  `peer does not support RDMA, continuing with TCP`）；**TCP 的 SET 不是带宽数**（1 MiB 53 µs
  = 19.8 GB/s 超过 40GbE 物理上限，是写进内核缓冲就返回），TCP 列只有 GET 是诚实往返。
- `e3/artifacts/r14-gates.md`：本轮全部数字与口径——R1（`eee3ff50…4b85`，与 round 10/13
  逐字节相同）、R2 graph（`Z_FNV64 1fcce799edeede7a`、相对误差 `1.09441352e-07`、`PASS`）、
  D2H/H2D 五档（1 MiB 35 µs / 29.96 GB/s）、G10 传输与四片闸门、G7 协议层表、固态第 4 次盘点、
  G12 缺片的 Windows 侧全量清单，以及 R3/R4 下一轮的前置条件。
- `e3/scripts/r13_memlock.c`：量锁页预算的探针（`mlock` / 连续 `ibv_reg_mr` / 两 rail 各一块三种形状），
  配 `e3/state/r13-memlock-*.txt` 的原始日志。它把 STATE §9.8 前置 ⑤ 结掉：**上限是累计
  `RLIMIT_MEMLOCK`**，395-A 非 root 为 8 MiB（`mlock` 8 MiB 成功、9 MiB `ENOMEM`；1 MiB MR 第 8 个失败；
  两 rail 各 4 MiB 恰好成功、各 5 MiB 第二个失败），root 与 `setcap cap_ipc_lock+ep` 都能绕过
  （实测 32 MiB `mlock`、64 MiB MR）。两个坑：`/tmp` 是 `nosuid` 挂载 → file capability 被忽略；
  `tools/roce/mem.cpp` 把每个 buffer 向上取整到 2 MiB，`--staging-mib 3` 实际锁 4 MiB/rail。
  两台不对称（B 非 root 是 unlimited），所以大窗口只会在 395-A 上以"第二条 rail ENOMEM"静默降级
  （ADR-0018 附录 9）。现役二进制同样撞这堵墙：同一份 `comm_pair --staging-mib 8 --mode idle`，
  A 上非 root 直接 `transport setup failed: ibv_reg_mr: Cannot allocate memory`（rc=1、没有 `INFO` 行），
  root 下 `rails_up=2`、`MODE idle OK`、rc=0。
- `e3/scripts/r13_ssd_scan.sh`：只读的移动固态盘点（`lsblk -S`/`blkid`/`lsusb -t`/`dmesg`/挂载点），
  给"盘上有现成模型就不用传 78 GB"这条捷径一个可重跑的判据。第三次实测仍是盘不在机器上。
- `e3/artifacts/r13-gates.md`：R1/R2 在现二进制上的复验数字（R1 文本 sha256 `eee3ff50…` 与 round 10
  逐字节相同；R2 `Z_FNV64 1fcce799edeede7a`、rel `1.09441352e-07`、`A2AV_VERIFY PASS`）、
  D2H/H2D 五档复测、固态盘点、锁页预算全文与下一轮开工条件。
- `tools/roce/`：数据面完成超时从硬编码改成**可配**。`RailSet::poll_slice_ns` 由
  `ROCE_POLL_SLICE_US`（钳位 50 µs–60 s）或 `comm_pair --poll-ms` 设定，`exchange2()`/`write_to()`
  用它代替原来写死的 2 s，实际值打进 `INFO ... poll_slice_us=`。这条值就是**拔掉一条 rail 的代价**：
  同一个 20000 次 allreduce 的闸门，2 s / 200 ms / 50 ms 三档的单次最差是 2002.4 / 202.2 / 52.0 ms
  （线性、截距约 2 ms），三档都 401/401 校验通过、`retries=1`、rc=0；不拔线的对照跑 20000 次
  `retries=0`、最差 3.2 ms、p99 2.7 ms —— 50 ms 有 15× 余量，故 R3 的建议默认是 50–100 ms，
  2 s 只留在人手跑的闸门里（ADR-0018 附录 8）。
- `tools/runner/`：`comm_op` 现在存**每次调用的延迟样本**（每 tag 上限 128 Ki，溢出计入
  `samples_dropped`），`ggml_comm_report()` 除 avg/max 外打 `p50_us`/`p99_us`，并加一行
  `COMM_ALL`（所有 tag 合并 + `worst_tag`）。字段只增不改，旧的 `COMM_STAT tag=… avg_us=` 匹配仍有效。
  第一次用就关掉了 round 11 的悬案：1 MiB 集合算子的 avg 0.73 ms 而 p50 只有 0.485 ms、p99 2.9 ms
  （双峰、约 1/1500 的 2.0–2.9 ms 离群），所以「三次运行均值 0.749/1.004/1.238 ms」是离群率差异，
  不是通信变慢；拔线后 p50/p99 不变（485/2879 → 484/2822 µs），只有 max 变成超时值。
- `tools/runner/`：`comm_pair --mode sched` 新增 `--pin-accel`（在 `alloc_graph` 前用
  `ggml_backend_sched_set_tensor_backend()` 把集合算子之后的 `mul_mat` 钉回加速器）、`SCHED_BUF`
  （集合算子输出实际落在哪个 buffer）、`Y_FNV64`/`YREF_FNV64`/`Y_MAX_REL_ERR`（把集合算子**自己的输出**
  与单机 `(W0+W1)·x` 比对，用来区分「通信算错」和「结果没活着送到消费者」）。
  实测负结果见 `### 变更`。
- `e3/scripts/r12_noflap.py`：拔线闸门的对照驱动 —— 同一套 setup、同一个循环、同样 20000 次，
  只是不碰链路，用来证明小超时不是被自然抖动骗出来的（`retries=0` 才算通过）。
- `tools/runner/`：给集合算子加**按 tag 的通信账**，并把 R2 的两条遗留缺口各做成一个闸门。
  `ggml_comm_allreduce_tagged()` / `ggml_comm_report()` 让每个图节点带 tag，回调里记 calls/bytes/avg_us/max_us，
  退出时打 `COMM_STAT` 行；`comm_pair --mode sched` 把同一张图交给 `ggml_backend_sched(ROCm0, CPU)` 并读回
  布局/split/copy 数，`--mode survive` 反复执行一个 allreduce 节点并逐次校验；`e3/scripts/r2_gate.py` 新增
  `sched` / `survive` 两个 action 与 `--swap-rails`、`--tag-suffix`，`e3/scripts/r11_op_failover.sh` 在拔
  `enp101s0` 的同时跑客户端（按 PID 收尾，不按进程名）。
- 实测（R2 缺口①，双机）：sched 把集合算子前的 `mul_mat` 放 ROCm0、集合算子与**其后的** `mul_mat` 放 CPU
  （`n_splits=2 copies=1`），与单机参考相对误差 `1.09e-7`（payload 1 KiB）/`1.16e-7`（8 KiB）；D2H+H2D 往返
  18 µs（占整图 0.5%）/21 µs（0.8%）；同一张图 sched 2.5–3.5 ms，纯 CPU 7 µs（1 KiB）/1.4 ms（8 KiB），
  整图留加速器 56–297 µs —— 约 1 ms 是与尺寸无关的调度开销。调度器不会把 CPU 节点之后的节点搬回加速器。
- 实测（R2 缺口②，双机）：一个 allreduce 节点连跑 20000 次、中途真拔 `enp101s0`（控制面留在 `enp101s0d1`），
  `retries=1 rails_up=1`、401 次全量抽查零错、rc=0；单次最差 **2002–2003 ms**，正好是 `rail.cpp` 的
  `kPollSlice`（2 s 完成超时），此后不再停顿。链路全程不回接的对照组同样 PASS。同一算子三次总均值
  0.749/1.004/1.238 ms、逐次样本 0.43–0.52 ms，现有账只有 avg/max → **不宣称拔线后降速**，需要 p50/p99。
- `tools/runner/`：M2 自研 runner 的头两片（R1 单机等价、R2 通信进图）。
  `runner.cpp` 直接链 `libllama`/`libggml` 自建 batch（`llama_batch_ext_*` + `llama_process`，与 fork 的 CLI
  走同一套新 API，不用已废弃的 `llama_decode`），`comm_op.{h,cpp}` 用 `ggml_map_custom1/2` 把 allreduce 与
  alltoallv 做成图算子、回调里调 `tools/roce`，`comm_pair.cpp` 是两机闸门驱动。仓库根新增
  `make runner` / `make runner-comm`。
- 实测（R1，395-B，olMoE q4_k_m）：同一 prompt、贪心 `-n 32`，runner 生成文本与 fork 的非交互 completion
  CLI 逐字节相同（120 B，sha256 `eee3ff50…`，只差 CLI 自己补的两个换行），两次自比的 token id 与文本都相同；
  runner 的 32 个 token id 与把 CLI 文本重新分词的 id 完全一致。反例记录：本 fork 的 `llama-cli` 已是对话 TUI
  （闭着 stdin 也打印命令表并阻塞），`-st` 还会套 ChatML 模板，所以对照用的是同一源码树的 `llama-completion -no-cnv`。
- 实测（R2，双机）：图 `matmul → allreduce → matmul` 与单机参考最大相对误差 `1.09e-7`（判据 1e-3，fp16 容差），
  两端 z 的 FNV-1a 相同；变长 alltoallv（双向计数 8/5 不相等）逐值校验通过；1 MiB allreduce 单算子
  1.006 ms（1.04 GB/s）、4 MiB 2.02 ms（2.08 GB/s）；APU 上 1 MiB D2H 35 µs、4 MiB 140 µs、16 MiB 604 µs，
  即 1 MiB 集合通信里搬运只占 3.5%。口径：单算子、单 rail、无分条、观测未介入。
- `tools/roce/rpc-multirail/apply_rpc_tensorhash2.py` + `ggml-rpc-tensorhash2.diff`：把端到端哈希闸门补到
  **响应方向**——客户端在 dispatcher 里对 GET/GET2D 响应落地的 buffer 打 FNV-1a（一处覆盖同步回调与
  `get_tensor_async` 两条路径），服务端对即将上线的 `response` 向量打同一个 hash；每行加 `dir=set|get|get2d`
  （客户端 SET 行另有 `via=sync|async`），比对工具**按方向分组**再比。实测每腿 17 笔 GET / 3,420,672 B，
  两端相同；分条开/关两次 3 腿矩阵的两个方向 digest 完全相同；拔 rail 的两腿同样相同，另有一组 3 腿**每腿都拔** rail（腿间等 LOWER_UP）同样 3/3 rc=0、两个方向 digest 与干净腿相同。
- `tools/roce/rpc-multirail/`：`GET_TENSOR` 一直在跑，只是计数器看不见它——`llama.cpp` 用
  `ggml_backend_tensor_get_async` 取 logits，走 `send_async`，而 `g_rpc_send_n[...]` 只在
  `rpc_dispatcher::send()` 里自增。同一条盲区顺带解释了 `GET2D=0`（那里是真的 0 次，`llama-context` 只用 1D）。
- `tools/roce/rpc-multirail/apply_rpc_tensorhash.py` + `ggml-rpc-tensorhash.diff`：给 `SET_TENSOR` 载荷加端到端
  哈希闸门——两端对同一笔载荷打 FNV-1a（服务端按自己的 16 MiB 接收分块续算，等价于整笔一次算完），日志比对
  就是逐字节比对。只观测、不改分支；必须用 `fprintf(stderr, …)` 而不是 `LOG_INFO`，否则多线程日志会把上一条的
  尾巴拼到同一物理行，两端看起来「不相等」。
- `tools/roce/rpc-multirail/`：`transport.cpp` 在 QP 到 RTS 之后用 `ibv_query_qp` 读回 `timeout` / `retry_cnt`
  并打印——`ibv_modify_qp` 返回 0 不等于值真的生效（实测请求 10 与 12 都被驱动报成 16）。只加日志。
- `tools/roce/rpc-multirail/`：把双 rail 传输接到 `--rpc`（`ggml-rpc` 的 `Transport` seam）——probe 遍历所有 port、
  第二 rail 借用第一 rail 的 context/PD/完成通道、多 rail 能力藏在 24 B caps 的 `psn` 高 8 位（不改 wire 格式，
  旧对端仍走单 QP 字节流）、`GGML_RPC_NO_RAIL2` / `GGML_RPC_STRIPE` 两个开关。
  实测：补上了 fork 里 `ib_port = 1` 写死导致「从 rail1 端点进来的连接静默退回 TCP」的缺口——改前该端点两条 rail
  的计数器增量都是 0，改后载荷全走 port 2（1.10e9 计数单位）、port 1 保持 0。**分条数据面仍有稳定可复现的 bug，
  所以 stripe 保持 opt-in**；口径、矩阵与未完成项见 `e3/artifacts/rpc-multirail.md`（内网笔记树，不进库）。
- `tools/roce/`：双 rail RoCE v2 自研传输与集合通信（M1/T1+T2）——`verbs`/`mem`/`rail`/`ops` 四个模块、
  `test.cpp` 正确性闸门、`bench.cpp` 延迟/带宽/TCP 对照腿，自带 `Makefile` 与 `CMakeLists.txt`；
  仓库根新增 `make roce-test` / `make roce-bench`（转发到 `tools/roce`）。
  闸门实测：10 GiB/方向逐块校验一致、拔掉一条 rail 后 allreduce 仍完成并能重连、ASAN 全绿；
  数字口径与未达标项（1 MiB 仅 1.77× TCP）写在 `e3/artifacts/roce-lib.md`（内网笔记树，不进库）。
- ADR-0018：双 rail RoCE v2 + multirail 传输的取舍——两条独立 /31、控制面 TCP 走 rail1、
  数据面 RDMA、按地址选 GID、单 rail 失效降级；**明确不承诺带宽加总**（实测 27.58 双 vs 27.76 单 Gb/s）。
- `docs/adoption.md`：`agent-ready-repo-spec` **3.0.0** 采用记录——目标档位 L2、每项决定的落点、未采用项与理由、已排期缺口、平台设置表（含"谁能改"）、复审日期。对应 `adoption/record`（旧 `R063`）；同时为 R005/R043/R061 的偏离留下书面理由。
- E3-min 离线件：`engine/backend/trace.py`（JSONL 路由 trace 协议 v0：校验/画像/hotness 侧车，ADR-0015 附件 A）、`engine/backend/adapter.py`（runner 契约，只组命令不谎称执行）、`engine/cli/trace_stats.py`。
- `.tasks/TASK-001.md`：E3A 真 trace 捕获任务卡（done_when/evidence/子卡 001a-c；status=blocked 待指令）。
- 测试新增 7 项：协议严格校验、measured→unit uid 映射、measured hotness 贯通 plan/cache、adapter 契约不越权（项数以 `make engine-test` 的输出为准）。
- `engine/cli/run_sim.py`：新增 `--trace-jsonl`——用**实测路由器 trace**（协议 v0）替代合成生成器：
  trace 只读一次、按 (layer, expert) 逐条回放，再经每个文件自己的单元 uid 展开，因此多量化 A/B 的唯一变量
  仍是"每专家字节"；每行 `trace_source` 报 `measured:<file>(decisions=…,expert_hits=…)`。
  不传该参数时行为完全不变（合成路径与标注维持原样）。
- 测试 +2 项（项数以 `make engine-test` 输出为准）：`run_sim --trace-jsonl` 的 measured 标注与
  "同一条序列喂所有文件"断言；trace 层号在 checkpoint 里不存在时拒绝（rc=2，不静默空跑）。
- 测试 +4 项（共 31）：协议严格校验、measured→unit uid 映射、measured hotness 贯通 plan/cache、adapter 契约不越权。
### 实测
- olMoE-1B-7B q4_k_m 真路由 trace（45,855 条决策、16 层、每层 ≥1,200 个 token_pos）过了
  `engine.backend.trace` 严格校验与 `build_hotness` 映射（3,072 个专家单元权重，0 个未知层/id）；
  采集方法、三处读回陷阱与未达标项写在 `e3/artifacts/moe-trace.md`（内网笔记树，不进库）。
- measured A/B（同一 trace、六个预算）：同字节预算下 q2_k 命中率更高（1 GiB 92.89% vs 79.20%）；
  同"常驻字节占比"下两条量化线几乎重合（0.25 GiB 57.11% vs 57.00%）——位宽不改变路由。
- 路由接近均匀：top1 占比 3.4–5.8%，覆盖 90% 访问需 54/64 个专家，"少数热专家"假设在 olMoE 上不成立。
- UD-IQ4_XS（`qwen4exp`）在 host-a 上从源码构建 llama-k1 并跑通：4 片合计 **93,672,359,738 B** 权重加载成功，
  同参数两轮生成的文本**逐字节相同**（sha256 `5f2c61ee…`）；两轮 prompt 97.1 / 98.7 t/s、generation
  25.1 / 25.2 t/s（`-n 16`、512 上下文、单次短跑口径，**不作稳态性能结论**）。
  方法与未做项（无 golden 对照）见内网 `e3/artifacts/udiq-runtime.md`。
- GSQ-RCO 第 6 片：两台机器都没有该片，模型目录也没有任何来源信息，而 `SHA256SUMS`/`sizes.expected`/`verify.log`
  三份清单**自身只有 5 项**——即"自校验全 OK 但模型不完整"。分片完整性算术（1042 vs 声明 1043）不闭合，
  故运行时验证**未启动**（缺的是数据，不是代码）。
### 新增
- `engine/backend/trace.py::resolve_shards()` + `build_hotness` 分片感知：分片 checkpoint 的第一片只有元数据
  （0 张量），旧实现单文件扫描会对真模型报 `checkpoint ... has no expert units`。现在按 `split.*` 解析全部
  分片、校验"各片张量数合计 == `split.tensors.count`"（ADR-0017 C2），缺片先报缺片。
  `--model` 也可传逗号分隔的显式分片列表。顺带记一个格式坑：**文件名 1-based（`-00001-of-00004`）而
  `split.no` 0-based**，按 `split.no` 直接拼文件名会去找不存在的 `-00000-of-…`。
- 测试 +5（`SplitCheckpointHotness`：全部分片解析、显式列表、缺片即报、张量算术不闭合即报、
  单文件路径行为不变）；全量 **41 tests OK (skipped=4)**。
### 实测
- 第二个模型的真 trace：UD-IQ4_XS（`qwen4exp`，48 层 × 512 专家）**21,277 条决策、48/48 层**
  （层 0–46 各 452 个位置、层 47 为 33），`top_k` 不一致 0 行，`build_hotness` 产出 **73,728** 个单元权重、
  未知层 `[]`、专家 id 越界 0，分片张量算术 1224 == 声明 1224。
  逐层 top1 占比 **0.4%–0.9%**、90% 覆盖需 **439–444/512** 个专家 → 与 olMoE 同向（"少数热专家"不成立）。
  采集参数、未做项（该模型未做重跑复现、无量化 A/B）见内网 `e3/artifacts/moe-trace.md` §9。
### 变更
- `ROADMAP.md` 状态板按实测重写：E1b/E2 的 **"measured" 半边记为完成**（真路由 trace 换入，A/B 六预算逐行带 `trace_source=measured:<file>`），E1b 的"输出逐 token 不变"**明确记为未验**——证据只到专家 slab 字节级（3072 单元 sha256 全等）；**E3-min 新增为一整节并记为 COMPLETE**（两条真 trace：45,855 条 / 16 层、21,277 条 / 48 层，严格校验 + 三次逐字节一致）；E3 记为**负结果**并附八轮 × 单机对比表（+21.64 / +20.98 / +22.13 / +20.07 / +19.74 / +19.96 / +20.14 / +19.72 %）、"集合算子内部只占差距 11%"与容量表（53.692% / 2,439.2 MiB 对 100% / 4,299.2 MiB）；E3 的机器侧（`tools/runner/`、`tools/roce/`、ADR-0018）在 `feat/roce-transport` 分支，本分支只带 trace/引擎侧。
- `engine/README.md` 补实测表，每张表带口径与来源：真路由 trace 两条（均标 `trace_source`）、**measured A/B 六预算**（1 GiB 79.20% → 92.89%、2 GiB 98.42% → 98.99%、4 GiB 两者 99.73% 且 0 驱逐；同常驻占比 0.25 GiB 57.00% vs 57.11%）、量化线加载器矩阵（UD-IQ4_XS 4/4、UD-IQ3_XXS 4/4、GSQ-RCO 5/5 且完整性算术不闭合）、运行时复证（UD-IQ4_XS 加载 **93,672,359,738 B** 两轮逐字节相同；GSQ-RCO 负向对照 rc=1 / 0.17 s；247.57 GiB 对 124 GiB UMA 的算术），以及"路由近均匀"这条负结果（olMoE top1 3.4–5.8%、90% 覆盖 54/64；qwen4exp 0.4–0.9%、439–444/512）。项数改为以 `make engine-test` 输出为准（本分支实测 **41 项**、`skipped=4`）。
- `engine/README.md` 的"真件资产"由内网路径改成**取件 + 校验 + 跑测试的复现命令**（两个 olMoE 量化件按 `allenai/OLMoE-1B-7B-0924-GGUF`、Apache-2.0，落盘先比大小再比 sha256；权重不进 git）。`README.md`/`README.en.md` 只做最小干预：过期条目改指实测表、ADR 范围改为 0001–0017、补真件 env 与复现命令指引，章节结构未动、中英同步。
### 修复
- ADR 与"实测/负结果"小节对齐：ADR-0015 补第二个模型（qwen4exp 21,277 条 / 48 层）、measured A/B 换入与"路由近均匀"这条负结果；ADR-0016 补一次运行时实测（UD-IQ4_XS 93,672,359,738 B 两轮逐字节相同）并把 **GSQ-RCO 没有运行时证据**这条负结果写明（缺第 6 片 + 247.57 GiB 对 124 GiB UMA 装不下），顺带收掉"三条量化线都跑通"这种说法；ADR-0017 补契约的两次运行时检验（缺片时 0.17 s 即拒绝 = C2 的可执行形态；判据被改写为双机 `-n 64`）。
- `README.md`/`README.en.md` 的过期指针：`engine/` 那行从"E3-min 离线件已铺 / 27 项单测"改为**已完成并指向实测表**；"真 runner 在 `.tasks/TASK-001.md`（阻塞待指令）"与"ADR 0001–0014"一并改到当前事实（TASK-001 已收口、ADR 到 0017）。两处中英同步，未改章节结构。
- 逐条对账（round 2）：`engine/README.md` 的 E0 九行表与 E1 合成 trace 表有两处**证据缺失**（`e3/` 下没有产出它们的日志），已在表下写明，并把 E1 那条失效指针（合成版 `sim-ab.md` 已被 measured 版取代）改指到真正记录该数的那份文件；数字不删也不补。`ROADMAP.md` E0 的 `Evidence table` 同步注明。
### 变更
- ADR-0015（后端选型与 trace 提取）草案入库（status=proposed，随 TASK-001 开工定稿）；同日随 TASK-001 收口转为 accepted，见下条与「修复」里的 2026-12-01 追加。
- ADR-0015 转 **accepted**：附件 A 协议已由 45,855 行实测 trace 验证，并补两条实现约束
  （必须用调度器 eval callback 读回；`token_pos` 必须由 `ubatch.output` 映射）。
- 新增 **ADR-0016**（基座与量化线复核：维持 llama.cpp fork + GGUF 单栈，SGLang 与 AWQ 不引入）
  与 **ADR-0017**（UD_IQ/GSQ-RCO 契约 C1–C7：每张量 type/size 是唯一计量单位，分片完整性由 `split.*`
  算术判定，清单不能作为完整性证据）；ADR 索引同步。
### 新增
- `AGENTS.md`：人与 Agent 共用的协作规则（启动/收尾顺序、修改边界、不可逆操作审批清单、身份与归属、安全基线、完成判定、交接契约、门禁位置、元规则）。
- 协作入口六件：`.github/CODEOWNERS`、`.github/PULL_REQUEST_TEMPLATE.md`、`.github/ISSUE_TEMPLATE/{bug,feature}.yml` + `config.yml`、`SECURITY.md`、`CONTRIBUTING.md`，对应 `R011` / `R012` / `R013` / `R020` / `R010`；`docs/index.md` 治理节补两个入口。PR 模板里含 agent 参与声明与「怎么回滚」两节（`R048` / `R049`）。
- 根文件补齐：`.editorconfig`（utf-8 / LF / 末尾换行 / Markdown 不 trim 行尾）与 `.gitattributes`（`* text=auto eol=lf` + 二进制判定），对应 `R015` / `R016`。仓库 blob 本来就是 LF（114 个文件），所以这次只声明、不重归一化。
- `NOTICE`：Apache-2.0 的著作权人声明（`Copyright (c) 2026 ArtomYuan`）——`LICENSE` 正文是协议文本，不写具体权利人，对应 `R027`；README 中英两版的许可指针同步指向它。
- `docs/HANDOFF.template.md`：交接快照字段模板（实例只存内网 docs 树，不进公开库）。
- `tools/security/scan_identifiers.py` + `make security-scan`：推送前硬门禁（标识与凭据扫描，占位命名空间白名单，输出脱敏）。
- `tools/runner/comm_pair --mode staged`（+ `--bench-kib`、`--skip-compute`）与
  `e3/scripts/r2_gate.py staged`：R3 的底座闸门——accel 上算 matmul → 显式 D2H（直接写进集合算子要读的
  CPU 张量）→ CPU 图里的 `allreduce` → 显式 H2D（直接取该节点输出）→ accel 上算第二个 matmul，
  并且**同时**给单机 CPU 参考（判据）与单机 accel 参考（分离 iGPU 归约顺序的贡献），每阶段报 p50/p99。
  两机四个尺寸全 PASS，最差相对误差 `2.35e-07`（判据 `1e-3`）。`--bench-kib` 给单算子补上 1 MiB 以下的
  尺寸曲线（4 KiB–1 MiB，无断崖，1 MiB = 429 µs = 2.44 GB/s = 70% 单 rail 线速）。
- `e3/artifacts/r16-gates.md`：本轮全部数字与口径——R3 底座的四个尺寸闸门与分档预算、单算子尺寸曲线、
  **"同进程里跑一次 accel matmul 会让随后的集合算子从 35 µs 变 1.6 ms"**（跳过 matmul 立刻回到 35 µs，
  机制未分离，三个一分钟级的判定实验已写死）、`--skip-compute` 负向对照（两端 digest 相同而答案是错的）、
  R1/R2 第五次复验、`calls=1` 的 `COMM_STAT` 在同一天 349→105,954 µs（303×）、固态第 6 查、
  以及 G12 的新证据：源侧 `SHA256SUMS`/`sizes.expected` **只有 5 片**，缺片在发布侧清单里就不存在。

### 修复
- ADR 状态与"实测/负结果"小节对齐：ADR-0015 由 **proposed 转 accepted**（附件 A 的协议被 45,855 行真 trace 走通），并补上第二个模型（qwen4exp 21,277 条 / 48 层）、measured A/B 换入与"路由近均匀"这条负结果；ADR-0018 补一节收束清单（状态、实测项、负结果项），并把**构建统一那条根因与修法**写明白——两端 `libggml-hip` 不同不是源码问题，是**编译器解析到的 C++ 头不同**（一台只有 `c++/15`，另一台同时装了 15 与 16 而 clang 抓到 `c++/16`），一个参数钉住：`-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`；钉住后五个库与 150 个目标文件全部逐字节相同（`libggml-hip` 两端都是 `7d3242a150366052`、83,676,552 B），跨机 GPU 的 ids 与 logits 也逐字节相同（`rel_max=0.000000e+00`）。
- `README.md`/`README.en.md` 的过期指针：`engine/` 那行从"E3-min 离线件已铺"改为**已完成并指向实测表**；"真 runner 在 `.tasks/TASK-001.md`（阻塞待指令）"改为指 `tools/runner/`（R1/R2 过闸门、E3 双机速度判据未过），并说明 `engine/parallel/{tp,ep}` 仍不存在。两处中英同步，未改章节结构。
- **round 36 的 `rel=2.949e-02` 口径是错的（round 37 更正）**：那一列记的是"v4/v8 的重结合"，实测是
  **对着 CPU 参考**测的——gate 脚本先算 `REF=/tmp/r36-ref-ngl$NGL.logits`，`refcpu` 分支之后才把 `NGL` 置 0，
  于是 CPU 腿把 GPU 参考的 logits 文件覆盖成自己的（今天 round 36 那份文件是 `d808a816dde28f5f`，正是 round 37
  的 CPU 参考；两轮 TP logits 逐字节相同 `ab41e8bf…`，所以计算没变、被比较的文件变了）。同一文件三种算法：
  对 CPU 参考 **2.949e-02**（复现）、对 GPU 参考 **1.871e-02**、GPU 参考 vs CPU 参考（无 TP）**3.087e-02**
  ⇒ TP 自身的重组误差比两个后端之差还小。`e3/scripts/r37_tp_gate.sh` 已改成 `case` 之后再定 `REF`，CPU 参考
  单独命名 `/tmp/r37-refcpu.logits`，两者不会再互相覆盖。ADR-0018 附录 34 §3。
- **v8 的空指针是集合钩子（round 36，v11 一行修）**：round 35 记的三个候选（`ggml_dup_tensor()` 的旧
  `nb[]`、k1 分叉的装载后钩子、`size_data/size_done` 账）**全否**。真相：中断上下文的 `rip=(nil)` ⇒ 不是空数据读
  而是**跳到地址 0**；`STAGE model_load_ok` + `MEMSTAT after_model_load`（VmRSS 372,496 kB）证明**模型装载成功**，
  崩在 `llama_init_from_model()` → `resolve_fused_ops()` → `graph_reserve(1,1,1,…)` → `model.build_graph()` →
  层 0 的 `build_moe_ffn`。成因：v8 的 `const bool tp_pre = g_tp_shard.axis == 2;` **漏了 `g_tp.fn != nullptr`**，
  而 shard 在装载前配置、集合钩子在 `llama_init_from_model()` 返回后才装 —— 保留图走了"半张量已就位"分支，
  接着 `g_tp.fn(...)` 跳空（v4 的条件一直有这一项，v8 抄丢了）。修法：
  `axis == 2 && g_tp.world > 1 && g_tp.fn != nullptr`。保留图只量缓冲、从不执行，且半张量满足
  `up->ne[1] == down->ne[0]`，所以那里退回整算术路径既正确也安全。**规则**：装载期的半张量可以武装图里的算术，
  不能武装图里的传输。顺带修两个 applier 坑：`patch_v8_h()` 在 `llama.h` 里没留 marker（第二次 `apply` 直接
  "v8 memstat declaration matched 0 times"）；`auto * gf = model.build_graph(gparams);` 在
  `llama-context.cpp` 里出现两次，里程碑锚点改为带前缀两条语句。ADR-0018 附录 33、`e3/artifacts/r36-gates.md` §1。
- **R4 v6 的路由掩码把视图当连续张量**（round 32 的 `rel=1.052`、ids `b3bc34ea…`）：`selected_experts` 是
  `ggml_view_4d()`，行距 256 B 而元素只有 8 个/token，v6 的线性遍历在 `n_tokens > 1` 时读到别的 token 的 id；
  prompt 图正是填 KV cache 的那一遍，于是整条生成被污染（两 rank 错得对称、两后端各错一套）。
  修法见上一条，判据与证据在 `e3/artifacts/r33-gates.md` §4。
- 勘误（round 19 的读数）：`COMM_SLOW` 的 `slow_pct` **不是可比较的比例**。同一形状、同一二进制、同一天，
  默认档测到 **50.5% 与 61.4%**，round 19 是 44.6%；三者的差别不在代码或参数，而在"离开传输循环多久"
  （round 17 已量过 5%–50%）。因此 R3 报每层账时必须写测试时刻，且只允许与**同一次运行**的另一端对比；
  另外 round 19 的 45 里含着一次 warm-up（本轮实测那一次是 15–23 ms，恰是每腿的 `max_us`），
  扣除后是 44。判据口径见 `e3/artifacts/r20-gates.md` §4/§10、ADR-0018 附录 16 §2/§4。
- `e3/scripts/r2_gate.py --expect-fail`：负向对照只翻数值判据、不翻退出码判据，导致"按预期失败"的腿
  报 `OVERALL FAIL`（`comm_pair` 数值不合格时以 1 退出，而闸门仍在找 `RUN_RC 0`）。现在负向分支要求
  `RUN_RC 1`、正向分支仍要求 `RUN_RC 0`；用 `--staged-extra=--skip-compute --expect-fail` 重跑验证：
  `EQUAL_WITHIN_FP16 FAIL` + `RUN_RC 1` + 两端 `Z_FNV64 c8a6259ce7a13383` 相同 + `MAX_REL_ERR 1`
  → `OVERALL PASS`（第三次复现 ADR-0018 附录 8 的坑）。
- `tools/roce/rpc-multirail/`：分条现在是**有据的无损**，不再只有「rc=0」——30 轮 / 390 连接全部 rc=0、
  每轮 13/13 双 rail、0 错误行，且每轮客户端交给传输的载荷集与服务端收到的**逐字节相同**
  （1,480 笔 / 20,770,907,980 B，两端摘要相等）；中途真拔掉一条 rail 的那一轮同样 rc=0 且载荷集相同
  （296 笔 / 4,154,181,596 B）。分条仍 opt-in，改默认是行为变更，等所有者决定。
- `tools/roce/rpc-multirail/`：`timeout` 12 → 10 的 A/B 是**负结果**——拔 rail 的发现耗时
  4,138 / 4,190 / 4,246 / 4,362 ms 与请求值无关；读回显示本驱动把 10 和 12 都报成 16，重传预算不是由它决定的。
  已回到 12，不保留没有收益的行为变更，读回日志留作证据。
- `tools/roce/rpc-multirail/`：**分条（`GGML_RPC_STRIPE`）修好了**——根因是乱序暂存窗口比需要的少一帧：
  旧放弃条件是 `rx_parked_n >= RDMA_RX_DEPTH - 1`（= 7），而一次 80.60 MiB 推送（322 个交替 chunk）恰好需要
  8 帧（单变量 A/B：容量 7 → 3/3 失败、8 → 3/3 通过；round 6 那条 `seq=28, expected 13, 7 parked (giving up)`
  其实是容量上限，不是失步）。暂存改成「复制到堆暂存块 + 立刻把接收槽还回去」（容量 16 = 2× 余量，不占
  `RLIMIT_MEMLOCK`），非主 rail 的完成错误只降级该 rail（中途真拔掉一条 rail 时旧代码在发送端已经切走之后
  仍以 rc=134 abort，现在跑完 rc=0），并补上 `ibv_get_async_event` 轮询（此前一次都没读，QP fatal 全隐形）。
  实测：分条 3/3、不分条 3/3，全部 13/13 双 rail、0 错误行；拔 rail 后 rc=0（墙钟 6.90 s vs 正常 2.5 s，
  其中约 3.9 s 用于发现坏 rail）。**分条仍是 opt-in**，且「跑通」不等于「无损」——没有做逐字节对照。
- `tools/roce/rpc-multirail/`：**第二条 rail 在 server 侧从来没起来过**——一条 rail 注册 6.55 MB，两条 13.1 MB
  超过默认 8 MiB `RLIMIT_MEMLOCK`，第二次 `ibv_reg_mr` 回 ENOMEM 且失败被 `continue` 吞掉（只剩一句
  「no second rail found」，看起来像硬件没有第二个 port）。接收槽从 24 降到 8（两条 rail 4.72 MB），
  并把每一处资源创建失败改成带 errno 与 rlimit 的日志。实测：改后两端 13/13 连接 `RDMA(2 rails)`。
- `tools/roce/rpc-multirail/`：24 B rail-2 描述符改走 TCP 控制套接字，不再走刚激活的 rail0 RDMA ——
  RC 下对端 QP 未到 RTS 时早到的报文被丢，只能等 ack 超时重传（67 ms 起按次翻倍），每次连接多 250–450 ms。
  实测墙钟 7.4–10.0 s → 2.28–2.67 s，连接建立间隔 ~540 ms → ~20 ms。
- `tools/roce/rpc-multirail/`：接收端按帧 `seq` 重排并保留乱序帧的槽位作为背压。两条 rail 是两个完成队列、
  扫描顺序固定，到达顺序不等于发送顺序；按到达顺序消费会把载荷交错（实测把 8 B 的响应长度读成
  128693673984）。

### 变更
- `docs/index.md`：新增「我想知道这个库是怎么被管理的」一节，指向 `AGENTS.md`、`docs/adoption.md`、`ARCHIVE.md`、`ROADMAP.md` —— 治理文档此前在索引里没有入口。
- `CHANGELOG` 自身 `[Unreleased]` 的测试计数改为不写死：E3-min 实为测试 **+7 项**，项数以 `make engine-test` 输出为准（`release/no-stale-numbers`，旧 `R066`）。
- `ROADMAP.md` 状态板按实测重写：E1b/E2 的 **"measured" 半边记为完成**（真路由 trace 换入，A/B 六预算逐行带 `trace_source=measured:<file>`），E1b 的"输出逐 token 不变"**明确记为未验**——本库没有自己的前向路径，现有证据只到专家 slab 字节级（3072 单元 sha256 全等）；E3-min 记为 **COMPLETE**（两条真 trace：45,855 条 / 16 层与 21,277 条 / 48 层，严格校验 + 三次逐字节一致）；E3 记为**负结果**并附八轮 × 单机对比表（+21.64 / +20.98 / +22.13 / +20.07 / +19.74 / +19.96 / +20.14 / +19.72 %）；E3 一节新增容量表（53.692% / 2,439.2 MiB 对 100% / 4,299.2 MiB）与"53.692% 是地板"的算术（两条装载期分片轴要四个 rank 才成立）。
- `engine/README.md` 补实测表，每张表带口径与来源：真路由 trace 两条（olMoE 45,855 条 / 16 层；qwen4exp 21,277 条 / 48 层，均标 `trace_source`）、**measured A/B 六预算**（1 GiB 79.20% → 92.89%、2 GiB 98.42% → 98.99%、4 GiB 两者 99.73% 且 0 驱逐；同常驻占比 0.25 GiB 57.00% vs 57.11%）、量化线加载器矩阵（UD-IQ4_XS 4/4、UD-IQ3_XXS 4/4、GSQ-RCO 5/5 且完整性算术不闭合）、运行时复证（UD-IQ4_XS 加载 **93,672,359,738 B** 两轮逐字节相同；GSQ-RCO 负向对照 rc=1 / 0.17 s；247.57 GiB 对 124 GiB UMA 的算术），以及"路由近均匀"这条负结果（olMoE top1 3.4–5.8%、90% 覆盖 54/64；qwen4exp 0.4–0.9%、439–444/512）。测得的项数改为以 `make engine-test` 输出为准（本机实测 34 项、`skipped=4`；旧文里的"27 项"已过期）。
- `engine/README.md` 的"真件资产"由内网路径改成**取件 + 校验 + 跑测试的复现命令**（两个 olMoE 量化件按 `allenai/OLMoE-1B-7B-0924-GGUF`、Apache-2.0，落盘先比大小再比 sha256；权重不进 git）。`README.md`/`README.en.md` 只做最小干预：过期条目改指实测表、补真件 env 与复现命令指引，章节结构未动、中英同步。
- 分条改默认**已部署**（不再只是"源码改了、机器上跑旧的"）：两台机器把
  `ggml/src/ggml-rpc/transport.cpp` 从 `fd81e34c…` 换成 `c70a62b2…`（差异只有 `stripe` 开关那 1 个 hunk，
  5 删 19 增），重建 `libggml-rpc`，两端 `.so` 逐字节相同（`03280c61…`）。**在部署后的二进制上、不设任何
  分条环境变量**（两台 `env | grep -E '^(GGML_RPC_|ROCE_)'` 为空，这是查过的）重跑字节闸门：30 腿默认 +
  5 腿 `GGML_RPC_NO_STRIPE=1` + 3 腿中途真拔 rail（`DETECT_MS` 4203/4261/4355）＝ **38 腿全部 rc=0**，
  每腿 296 笔 SET / 4,154,181,596 B + 17 笔 GET / 3,420,672 B，两端 digest 每腿相同，且 38 腿只有一组
  digest（`e433d20f…` / `9a2b656b…`）。把前 3 腿按 multiplicity 聚合得 `9887db88…` / `53577457…`，
  与 round 9（opt-in 构建）公布的两个值**逐字符相同** —— 默认构建交付的字节与 opt-in 构建一致。
  "默认真的开着"是量出来的，不是读代码读出来的：同一腿 A 端 `port_rcv_data` 差
  551,098,206 / 550,992,972（比值 1.00），加 `NO_STRIPE=1` 为 1,102,090,089 / 1,089，**合计完全相同**
  （连接数不是判据：两种模式都打 13 次 `transport: RDMA(2 rails)`）。回退 = 运行时
  `GGML_RPC_NO_STRIPE=1`，或还原 `transport.cpp.r8fd81` + `*.r8` 三个备份后重建。ADR-0018 附录 11。
- `e3/scripts/r2_gate.py` 加 `--tag-prefix`：artifact 名带前缀（复跑不覆盖旧证据），`/tmp` 的 pid/log
  tag 保持原名（避免旧 pid 文件残留）。理由就是本轮：R1/R2 复验会重写 `graph-*.txt` 这类同名证据，
  一旦覆盖，前一轮的结论就失去了可核对的原始输出。
- 勘误（round 5/6 的旧结论）："395-A 非 root 连 3 MiB/rail 都注册不了"应改成"**累计**锁页预算 8 MiB
  会被 rail×槽位吃穿"。本轮用纯 MR 复现不出来（两 rail 各 3 MiB、甚至各 4 MiB 都成功），能对上 8 MiB
  的是 round 6 的 24 槽案例（13.1 MB），且只有当时进程是非 root 才成立（root 下 64 MiB MR 都行）。
  那次 3 MiB 为何失败仍未查清，按"未知"记录。
- `comm_pair` 的完成超时默认值从 2 s 改为 **100 ms**（`--poll-ms 2000` 精确复现旧行为，便于和历史数据对比）；
  `tools/roce` 库自身仍是 2 s —— 它还要服务一次性 bench / 建链路径，那里"对端慢"不等于"rail 死了"。
  依据：同一拔线闸门 2 s/200 ms/50 ms → 2002/202/52 ms 的线性关系，加上不拔线对照 20000 次 `retries=0`、
  p99 2.7 ms（100 ms 有 37× 余量）。新默认下重跑 `graph`（`Z_FNV64 1fcce799edeede7a`、rel `1.09441352e-07`）、
  `alltoall`（`A2AV_VERIFY PASS`）与 `survive`（`max_ms=103.046/103.089`、`retries=1`）全部 PASS。
  同一次 survive 里 `avg_ms` 从 0.622 单调升到 1.134 而 `p50_us=480`、`p99_us=2873` 不动 —— 升的是离群频率，
  不是典型调用，这正是加 p50/p99 的理由。
- `comm_op` 的通信账口径写明并扩大：每条 `COMM_STAT` 都是**回调内墙钟**（含本地拷贝，不含图调度），
  对称 exchange 下两端数字不同时**慢的那端是在等**，报"层内通信量"必须同时看两端；新增 p50/p99 与
  `COMM_ALL` 后，判断"拔线后是否变慢"改用分位数，不再用总均值。
- ADR-0018 追加第八条 addendum（2026-11-30 round 12）：①`poll_slice_ns` 的实测三档（2 s / 200 ms /
  50 ms → 2002 / 202 / 52 ms，斜率 1、截距约 2 ms）与"为什么不能直接改小"（对称失败假设，需要实测下限）；
  ②p50/p99 结掉附录 7 的悬案；③`sched --pin-accel` 的**负结果**：布局钉对了（`n_splits=3`、`z=ROCm0`）
  但数值全错（集合算子自身输出 `Y` 相对误差 1.0e7、整图 `Z` 绝对误差 2.776e9），**两端错成逐位相同**
  （跨机 digest 相等这条判据会误判通过，只有单机 CPU 参考抓得住），且它比对照**快 22%**——
  所以 R3 不以 `set_tensor_backend()` 为基础，改走"显式 D2H/H2D + CPU 图"。
- `GGML_RPC_STRIPE` 语义反转：分条改为**默认开启**，关闭用 `GGML_RPC_NO_STRIPE=1`（或
  `GGML_RPC_STRIPE=0`），`GGML_RPC_STRIPE=1` 仍可传但已是空操作；依据是附录 4/5 的两个字节闸门（ADR-0018
  附录 6）。**这次改的是源码，两台机器上跑的仍是旧默认**，重新部署需要两端重建并重跑字节闸门，未做即不算落地。
- `tools/roce` 侧没有分条开关，也不打算加：集合通信用单 rail，因为双 rail 实测不涨带宽（27.58 vs 27.76 Gb/s），
  "分条默认开启"在这半边是空操作——写进 ADR-0018 附录 6，免得下一个人去找一个不存在的开关。
- 传输判据：`1 MB ≥2× TCP` 改为 **≥1.5× TCP 且 ≥85% 线速**。旧判据本身就够不到：HCA 挂在 PCIe 3.0 x4
  （`LnkSta x4 (downgraded)`）上，实测 27.70–27.82 Gb/s = x4 线速的 88%，而 1 MiB 对 TCP 是 1.77×。两个条件
  必须同时报，否则一条慢 TCP 腿能把慢 RDMA 腿"判过"。
- ADR-0018 追加第三条 addendum（2026-11-30 round 7）：推翻「分条不可用」与「RNR 预算耗尽」两条旧判断，
  记录真正的容量边界（7 → 8）、非主 rail 降级、async event 轮询与拔 rail 实测；`timeout` 14 → 12、
  `min_rnr_timer` 1 → 14 标明为安全垫，不是根因。
- ADR-0018 追加第二条 addendum（2026-11-30 round 6）：memlock 根因、控制面走 TCP、按 `seq` 重排，
  以及修正前一条 addendum 里「两端 9/9 双 rail」的结论——那条只对 client 成立。分条仍标明不可用。
- ADR-0018 追加「RPC wiring」小节（2026-11-30）：记录 `ib_port = 1` 的缺口、扩容而不改 wire 格式的协商方式，
  以及「三次重复下 RDMA 只赢在 `avg_sync` 0.49→0.43 ms，吞吐与 TCP 相同」——中途单次测量得出的 3× 差已撤回。
- `docs/INDEX.md`：新增「我想知道这个库是怎么被管理的」一节，指向 `AGENTS.md`、`docs/adoption.md`、`ARCHIVE.md`、`ROADMAP.md` —— 治理文档此前在索引里没有入口。
- `CHANGELOG` 自身 `[Unreleased]` 的过期计数已更正：E3-min 实为测试 **+7 项（共 34）**，原记录偏低；并注明项数以 `make engine-test` 输出为准（`release/no-stale-numbers`，旧 `R066`）。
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

`v0.3.0 → v0.4.0`：新增专家缓存、mmap 字节段读取与 A/B 预算扫描，均为新增能力且向后兼容 → **minor**。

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

`v0.2.0 → v0.3.0`：新增加载器、放置规划与命令行（E0 闸门），向后兼容 → **minor**。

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

`engine-base-2026-11 → v0.2.0`：首个公开发布（仓库重定位为独立调度引擎），无先前版本可比 → 作为基线 **minor**。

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

