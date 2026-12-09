# 0018 — Dual-rail RoCE v2 with a self-built multirail transport (M1)

**Date:** 2026-11-30
**Status:** accepted (local only — the branch is not pushed). Closed 2026-12-01 with a negative result on the
TP=2 speed gate: the transport meets its corrected criterion, the two-machine form does not beat one box, and
its value is restated as capacity. See §「收束（2026-12-01）」and Addenda 39–46 for the speed line, Addendum 47
for the build unification.

**Superseded path (2026-12-01):** the RPC multirail patch set itself (`tools/roce/rpc-multirail/`)
was deleted — the self-built runner replaced it, so the RPC route is history rather than a fallback.
The measurements below stay as the record of what that route delivered on the wire.

## Context

Both boxes carry a dual-port ConnectX-3 Pro and two physically independent 40G links that used to be
bonded into one `bond0`. `ggml-rpc-server` moves tensors over a single TCP stream, so both ports were
being serialised behind one kernel socket. The M1 goal was to make **both** ports serve RDMA, ship a
multirail transport to replace that RPC path, and measure what the hardware actually delivers.

Two hardware facts decided the design before any code was written (`e3/artifacts/roce-bench.md`):

- Each HCA negotiates **PCIe Gen3 x4** (`LnkCap x8`, `LnkSta x4 (downgraded)`), so one rail tops out
  around 31.5 Gb/s of usable DMA; measured 27.7 Gb/s (≈88% of that ceil).
- Two rails on one HCA share that x4 link: concurrent perftest streams gave 14.29 + 14.29 = 28.58 Gb/s,
  and the self-built transport gives 27.76 (one rail) vs 27.58 (two rails striped). **There is no
  bandwidth aggregation to be had.**

## Options

1. Keep `bond0` and one TCP path; treat RDMA as unavailable. Cheapest, but leaves both RoCE ports unused
   and keeps the 18 Gb/s kernel-TCP ceiling.
2. Firmware route: `mlxconfig LINK_TYPE_P2=2` to force port 2 into IB mode. Requires a firmware write and
   a device reset — **out of scope without an explicit, per-invocation approval** (STATE §7).
3. Two independent /31 rails, one RC QP each, TCP control plane on rail 1, RDMA data plane on both, with
   per-rail failover and no claim of aggregated bandwidth. Implemented.

## Decision

**Option 3.** Concretely:

- `bond0` deleted; rail0 `enp101s0` and rail1 `enp101s0d1` are separate /31 point-to-point links with
  ARP isolation (`arp_ignore=1`, `arp_announce=2`) so a cross-rail reply cannot leak back.
- Port 2 is made a RoCE port **without touching firmware**: `options mlx4_core port_type_array=2,2` in
  `/etc/modprobe.d/mlx4-porttype.conf` plus a module reload. Firmware stays at the vendor revision.
- Transport in `tools/roce/`: structure borrowed from `ggml/src/ggml-rpc/transport.cpp`, code rewritten.
  GID choice matches the GID table entry's `ndev_ifindex` **and** its RoCE v2 IPv4-mapped address against
  the netdev's own address — never a hard-coded index (indices drift across link flaps: 3 ↔ 4 observed).
- Control plane (handshake, phase sync, collective metadata) is TCP over rail 1; the data plane is RDMA.
- Collectives for two ranks: `allreduce` = one exchange + local add, `allgather` = one exchange,
  `alltoallv` = one irregular exchange with counts carried on the control plane. Ring variants are
  pointless at N=2 and were not written.
- A rail that errors is marked down and the step is retried on the surviving rail; reconnect re-resolves
  the GID and waits for `PORT_ACTIVE` before RTR.

## Consequences

- **Do not** describe multirail as bandwidth doubling anywhere. Measured: 27.58 Gb/s dual vs 27.76 single
  (within noise). The value delivered is rail isolation, single-rail fault tolerance, and head-of-line
  separation between control and data traffic.
- The "1 MB ≥ 2× TCP" gate in the plan is **not met**: 1 MiB messages measure 26.67 Gb/s RDMA vs
  15.03 Gb/s kernel TCP (1.77×). The gap is PCIe width, not the transport; recovering x8 is a hardware
  action nobody has approved.
- Small-message round trip: 11 µs at 2 B/64 B/1 KiB (spin-then-backoff polling; a naive 1 µs `nanosleep`
  in the poll loop cost 1.4 ms per exchange and was replaced).
- 10 GiB per direction transfers verifiably byte-identical on both sides across 640 chunks, and an
  allreduce still completes after physically pulling one rail, then recovers when it comes back.
- If x8 is ever restored, re-measure before restating any bandwidth target — the 50–60 Gb/s figure from
  the original plan was an estimate that the hardware contradicted.

## 收束（2026-12-01）：状态 · 实测清单 · 负结果清单

这一节不是新的论证，是把 47 条附录里**要长期被引用的那几张数**和**被否掉的那几条路**集中到一处。
每条都指向产出它的附录或证据文件；本 ADR 自身不重算任何数字。

### 实测（measured，每条的产出物都在内网笔记树 `e3/`）

| 项 | 数 | 证据 |
|:--|:--|:--|
| 单 rail 带宽（1 MiB / 8 MiB，RC，1 QP） | **27.70–27.82 Gb/s**（Gen3 x4 上限 ≈31.5 的 88%） | `e3/artifacts/roce-bench.md` §2.1 |
| 小消息延迟（2 B，20000 次，`ib_write_lat` t_avg） | **1.00–1.01 µs** | 同上 §2.2 |
| 双 rail 并发（两进程） | 14.29 + 14.29 = **28.58 Gb/s**（不翻倍） | 同上 §5 |
| 自研传输（8 MiB，depth 8，单进程分条） | 单 rail **27.76** / 双 rail **27.58** Gb/s | `e3/artifacts/roce-lib.md` §4 |
| 内核 TCP 对照（同一根线） | 15.03–18.86 Gb/s（RDMA 1 MiB 26.67 ⇒ **1.77×**） | 同上；附录 6 |
| RPC 路径字节闸门 | 请求方向 30 腿 / 390 连接全 rc=0、每块两端 digest 相同；响应方向每腿 17 笔 / 3,420,672 B 两端相同 | 附录 4/5/11 |
| 拔 rail（物理 down） | allreduce 完成 → 恢复；`DETECT_MS` 4158/4292/4223 | 附录 3/11 |
| R1 runner 与 CLI 逐 token 一致 | 120 B 文本 sha256 `eee3ff50…`、ids 32/32，七轮复验同一值 | `e3/artifacts/runner-r1.md`、`r18-r1-gate.txt` |
| R2 集合算子进图 | 两机最大相对误差 **1.09e-7**（判据 1e-3），两端 digest 相同 | `e3/artifacts/runner-r2.md` |
| TP=2 数值正确性 | 16/16 层 ids 一致（`48ed5e045be53d2f`）、两 rank logits 逐位相同、`rel` 1.87e-02 属重结合类 | 附录 19/36–41 |
| TP=2 速度（8 个独立二进制） | 最好仍 **+19.72%**（p50 5.956 对 4.975 ms/token） | 附录 39–46、`e3/artifacts/r49-gates.md` §7 |
| 差距的构成 | 集合算子**内部**只占 **11%**（+8.8 µs/层）；**72 µs/层在回调之外，未定位** | `r49-gates.md` §6 |
| 双机容量（同一账本） | 专家分片 **53.692%** = 2,261,379,072 B、设备 **2,439.2 MiB**；单机 100% / **4,299.2 MiB** | `r49-gates.md` §8 |
| 构建统一 | 五个库 + 150/150 目标文件逐字节相同；`libggml-hip` 两端 **`7d3242a150366052`**、83,676,552 B；跨机 GPU ids/logits **`rel_max=0.000000e+00`** | 附录 47、`e3/state/r50-libs-fold.txt` |

### 构建不统一那条根因与修法（附录 47，写在这里因为它是所有跨机 GPU 数字的前提）

两端 `libggml-hip` 从 round 32 起就不同（A `85b76cd2` / B `14f26248`）。round 32/34 用目标文件、ELF 段
（31 段里 11 段相同，含 `.hip_fatbin`）、`.comment`、后端认领表判定为"一份实现、两次编译"——那是**判断**，
不是同一性：那些树是补丁叠出来的，两端各自 `git archive`，没有一轮证明过**输入**逐字节相同。
round 50 用构造消掉它，只有一个答案：

- **根因**：**编译器解析到的 C++ 头不同**。用工具链自己的驱动量（不是从目标文件反推）——
  `hipcc -E -x c++ -v /dev/null` 在一台解析 `/usr/include/c++/15`，另一台解析 **`c++/16`**
  （那台同时装了 15 与 16 两套 GCC），于是同一个 `.cu`、同一绝对路径、逐字节相同的命令行，
  两次 include 了**不同的 libstdc++**。
- **修法**：`-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`，两端都钉到 `c++/15`。
- 增量残留、CMake 缓存、构建时刻、路径嵌入、编译单元顺序这五类被构造排掉（新树、新构建目录、
  `SOURCE_DATE_EPOCH=1764547200`、两端同一绝对路径、同一 `-j32`）。
- 顺带修了两个只有从零构建才暴露的 bug：TP applier 的"从干净树打"入口从 v11 起坏了十四轮
  （锚点写的是无守卫那句，而 v8 早就写带守卫的），以及两端 `MOE_TRACE` 基础头停在 round 23 之前。
- **钉子不是改机器**：另一台仍装着 `c++/16`，任何漏掉该参数的构建会静默拿另一套头。
  **耐久做法是两端装同一版 GCC，没做。** 部署树 `~/src/tp-r32` 也没重建（两端现役库仍是旧的一对）。

### 负结果（照写，不许被后来的复述磨平成"待优化"）

1. **没有带宽聚合**：双 rail 28.58 Gb/s 对单 27.70（+3.2%），共享同一条 PCIe x4。任何"50–60 Gb/s"的说法都是错的。
2. **"1 MB ≥ 2× TCP" 判据未达**：实测 1.77×。缺口是 PCIe 宽度，不是传输层。
3. **`timeout` 不是旋钮**：驱动把请求值报成 16，A/B 为负，已回退 12（附录 4）。
4. **端口计数器证不了 RNR**：mlx4 不把重试暴露到 sysfs，42 个计数器只动了 4 个且全是流量（附录 14）。
5. **`set_tensor_backend` 钉住消费者会静默算错**：布局全对、`Y` 相对误差 1.0e7、两端逐位相同 ⇒
   跨机 digest 相等会误判通过（附录 8）。
6. **TP=2 速度是负的**：八个二进制落在 +19.7–22.1%，最好 +19.72%；要 ≤5% 还得再 −45.77 µs/层。
   `STOP_SPEED_LINE`。
7. **两条装载期分片轴在两个 rank 上不成立**：叠加要四个 rank（算术不是 bug），`twoaxis` 的 31.262%
   属于一条算不出模型的臂 ⇒ **53.692% 是地板**（附录 40）。
8. **掩码 op 的价不是"过一次界"**：没人读的 op 免费（+3.06 µs/层，n.s.）；价在那次回程的 `cast`
   （+12.09）与乘法（+6.03，n.s.）上（附录 42/44）。
9. **"每 token 16 次同步"才是地板的主因**，不是单次往返的字节量：字节减半墙钟无反应（附录 20/23）。
10. **回调外 72 µs/层未定位**：这只仪器（`TP_CALL_LOG`）看不到调度器与加速器那一侧（附录 46）。

## Evidence

- `e3/artifacts/roce-bench.md` — perftest matrix, PCIe attribution, dual-rail concurrency.
- `e3/artifacts/roce-lib.md` — transport/collective gates, three-way (1 rail / 2 rails / TCP) comparison.
- `e3/artifacts/roce/{test,testasan,bench}-*.txt` — raw runs on both sides.
- `e3/state/network.md`, `e3/state/roce-setup.md` — the network and port-type change, with rollback.

## Addendum — RPC wiring (2026-11-30)

Putting the transport behind `ggml-rpc` (the `llama-cli --rpc` path) instead of only behind the
standalone benchmark, because T1/T2 alone never proves the data plane is in the inference path.

**Found:** the fork's `transport.cpp` hard-codes `ib_port = 1` in `rdma_probe()`. Since the GID is
chosen by matching the *local* TCP address against the GID table, an endpoint reached through the
second rail matches no GID and the connection silently stays on TCP. Measured with per-port HCA
counters: endpoint on rail0 moved 1,102,091,050 units on port 1 and 0 on port 2; endpoint on rail1
moved **0 on both** — plain kernel TCP while `--rpc` reported success.

**Decided:**

- Probe all ports, keep address-based GID selection (indices drift, see above).
- Two rails per connection; the second borrows the first's context/PD/completion channel.
- No wire-format change: the multirail bit lives in the unused high byte of the 24-byte caps blob
  (`psn` is 24 bits), so old and new peers interoperate. A peer that does not advertise it keeps
  the original single-QP stream.
- Frame every send as header+payload with the rail id inside the frame, so a retried chunk cannot
  be misread.
- **Striping stays opt-in** (`GGML_RPC_STRIPE=1`). With it enabled, one connection in nine aborts at
  the first command in a real run; until that is root-caused the default keeps payloads on the
  arrival rail while still bringing up and monitoring both. Do not describe multirail over `--rpc`
  as delivered.

**Consequences, measured (3 repeats per configuration, same binary):** `avg_sync` 0.49 → 0.43 ms
versus TCP, `max_sync` 25.5 → 23.7 ms, and *equal* throughput (~899 MB/s both, PCIe x4 bound).
An earlier single-run comparison that showed a 3x difference was noise: identical configurations
varied 3.4x run to run, so single runs are not usable for this comparison.

Evidence: `e3/artifacts/rpc-multirail.md`; patch and applier in `tools/roce/rpc-multirail/`.

## Addendum 2 — the second rail was never up, and the control plane was slow (2026-11-30, round 6)

Re-running the *round-5 final build* (`RDMA_RX_DEPTH = 24`) against both rails turned up two defects
in the wiring, one of them invalidating what the addendum above claimed.

**1. The server side never had a second rail.** A's `RLIMIT_MEMLOCK` is 8 MiB (`ulimit -Hl` is the
same, so it cannot be raised without root); B's is unlimited. At 24 recv slots a rail registers
262,160 B tx + 6,291,840 B rx = 6,554,000 B, so the *second* registration of the process needs
13,108,000 B and `ibv_reg_mr` fails with ENOMEM. `rdma_conn_setup()` only returned `false` and
`rdma_probe_rail2()`'s `continue` swallowed it, leaving the misleading "no second rail found on this
device" — measured 13/13 connections on the server, while the client reported 13/13 second rails.
The claim "both rails active on 9/9 connections on both machines" was true only for the client.

**Decided:** 8 recv slots per rail (2,359,440 B, 4,718,880 B for two rails — 56% of the limit).
The wire protocol never has more than one message in flight because `framed_send` waits for each
send completion, so a deeper ring bought nothing. Every resource-failure path now logs its errno and
the process' `RLIMIT_MEMLOCK`, and `probe_rail2()` logs its footprint before deciding.

**2. The control-plane descriptor raced the peer's QP.** The 24-byte rail-2 descriptor went over
rail 0 RDMA, immediately after local activation. A SEND that reaches a peer whose QP is not yet in
RTS is dropped and only recovered by the requester's retransmission timer (`timeout = 14` → 67 ms,
doubling): 250–450 ms per connection on both sides, 13 connections, wall clock 2.3 s → 7.4–10.0 s.

**Decided:** exchange the descriptor over the TCP control socket. Both peers reach that point only
after the HELLO exchange with nothing else queued, and only when both advertised `RDMA_CAP_RAIL2`,
so this changes nothing for an unpatched peer. Measured after: ~20 ms per connection, wall clock
2.28–2.67 s, 13/13 connections `RDMA(2 rails)` on both ends, zero error lines.

**3. Arrival order is not send order.** Two rails are two completion queues and
`rdma_poll_any()` scans them in a fixed order, while the sender only waits for the send completion
(the peer's HCA taking the message, not the peer consuming it). The receiver now reassembles by the
frame `seq` and parks early frames, holding their slots back as back-pressure. A receiver that
consumed in arrival order silently interleaved payloads: a striped `GET_DEVICE_MEMORY` response size
came back as 128693673984 instead of 16.

**Still broken: striping.** With `GGML_RPC_STRIPE=1`, a 80.60 MiB `SET_TENSOR` desyncs in 3/3 runs.
The failure is now explicit (`RDMA frame out of sequence on rail 0: seq=28, expected 13, 7 parked`
on the receiver, `RDMA send failed on rail 1` on the sender) instead of silent corruption, and it
points at rail 1 going quiet mid-transfer while the sender's completion said the frame landed. The
transport never calls `ibv_get_async_event`, so a fatal QP/CQ event on a rail is currently
invisible — that is the next thing to fix. Striping remains opt-in and must not be described as
working; the default (two rails up, payload on the arrival rail) is what is verified.

Evidence: `e3/artifacts/rpc-multirail.md` §9; `e3/state/r6-mr2-a.txt` (ENOMEM), `r6-mr2-b.txt`,
`r6-a-srv-dual.txt`, `r6-3rounds-dual-fixed.txt`, `r6-strace.txt`, `r6-srv-strace-slow.txt`,
`r6-3rounds-stripe.txt`, `r6-3rounds-stripe2.txt`.

## Addendum 3 — striping works; the give-up bound was one frame too small (2026-11-30, round 7)

Addendum 2 ended with "still broken: striping". That is now wrong, and its proposed cause was wrong too.

**First, reproducibility.** The round-6 binary (same source, rebuilt) still fails 3/3 on the 80.60 MiB
`SET_TENSOR` today, so the failures were not environment drift.

**The cause is the reorder window, not the RNR budget.** Two single-variable A/Bs settled it:

- RNR window: setting `min_rnr_timer` back from 14 to 1 (round-6 value) while keeping everything else
  → 3/3 runs pass. So "an exhausted RNR budget killed the rail" was not the mechanism.
- Reorder capacity: with the new staging path but capacity pushed back to 7 → 3/3 runs fail, and the
  receiver says exactly what it said in round 6, one line further: `RDMA park pool exhausted on rail 0:
  seq=26, expected 11, 7 parked`. Capacity 8 → 3/3 pass.

The old give-up condition was `rx_parked_n >= RDMA_RX_DEPTH - 1`, i.e. 7, while an 80.60 MiB push
(322 alternating 256 KiB chunks) needs a window of exactly 8: the leading rail has 8 receive slots, and
all eight can be waiting for the single frame on the other rail. The `7 parked (giving up, the stream
cannot be resynchronised)` line was therefore not a desync at all — it was a capacity limit one frame
short. Concurrently, parked frames now have their bytes copied into an ordinary heap staging block and
the receive slot is posted back immediately, so parking cannot consume the sender's credits; the
capacity is 16 (2× the measured requirement) and costs heap, not `RLIMIT_MEMLOCK`.

**Second change: a dead rail must degrade, not abort.** With striping on, a real
`ip link set <rail1> down` mid-push flushes that QP's receives; the sender correctly fails over and
re-posts the chunk on the primary rail, but the receiving side used to treat the flushed completion as
fatal and killed the connection right after the sender had healed it (abort, exit code 134). Non-primary
rails now log the flush and are marked down while the stream continues on rail 0. Measured after the
change: the same link-down run finishes with exit code 0.

**Third change: read async events.** The transport never called `ibv_get_async_event`, so a fatal QP/CQ
event was invisible. It is now drained on every idle poll and on every failed completion; it reports
`port error` / `GID table change` with the rail, and marks that rail down.

`min_rnr_timer` stays at 14 (1.28 ms; ~9 ms of "peer has no receive slot" tolerance instead of ~70 µs)
as a safety margin, explicitly *not* as the fix, and `timeout` goes 14 → 12 (67 ms → 16.8 ms per ack
retry); the latter is not independently A/B'd and is only justified by the failover run.

**Verified after the change** (13 connections per run, both ends `RDMA(2 rails)`): striped 3/3 runs pass
with zero error lines, unstriped 3/3 pass, a mid-push rail loss finishes with rc=0 (wall 6.90 s vs 2.5 s
normal, ~3.9 s of it spent discovering the dead rail), and a rail that is already down at connect time
degrades to a single-rail run. Per-rail counters confirm the payload really is split across both rails
(+551.1 MB / +551.0 MB on one leg).

**Not proven:** no byte-for-byte check of a tensor that crossed a rail failover — "exits 0 and the
command succeeds" is not "lossless". The staging high-water mark is bounded by construction, not measured
per frame: 8 is inferred from the 7-fails/8-passes boundary. Striping stays opt-in; making it the default
needs a longer run matrix plus a data check.

Evidence: `e3/artifacts/rpc-multirail.md` §10; `e3/state/r7-r6variant-3rounds.txt` (round-6 binary still
fails), `r7-ab-3rounds.txt` (RNR A/B), `r7-d7-3rounds.txt` + `r7-park-evidence.txt` (capacity 7),
`r7-d8-3rounds.txt` (capacity 8), `r7-final-3rounds-stripe.txt`, `r7-final-3rounds-nostripe.txt`,
`r7-failover2.txt` (abort before), `r7-failover-final.txt` (rc=0 after), `r7-ctr-*-{before,after}.txt`,
`r7-verify-patch.txt` (patch set reproduces the deployed file byte for byte).

## Addendum 4 — striping is lossless, and `timeout` is not a knob (2026-11-30, round 8)

Addendum 3 ended with two open items: "no byte-for-byte check of a tensor that crossed a rail
failover" and "striping stays opt-in; making it the default needs a longer run matrix plus a data
check". Both are now answered, and one of addendum 3's own changes turns out to be inert.

**1. Payload integrity, measured on both ends.** An observation-only patch
(`apply_rpc_tensorhash.py`) prints an FNV-1a hash of every `SET_TENSOR` payload on the client and of
what the server actually received. The server continues the same hash across its 16 MiB receive
chunks, so one line covers one payload on both sides and the two logs can be compared as a
multiset of `(name, offset, size, hash)`. It writes with `fprintf(stderr, …)`: `LOG_INFO` emits the
prefix and the message in two writes, and with 13 connection threads a line can carry the tail of
another one, which makes identical payload sets look different.

Result: 6 blocks × 5 runs × 13 connections = **30 runs over 390 connections**, `GGML_RPC_STRIPE=1`,
every run exit code 0, 13/13 connections on both rails, zero error lines, and for every block the
client's payload set equals the server's **byte for byte** (1,480 payloads, 20,770,907,980 B,
digest identical). A run with rail 1 pulled mid-payload (the trigger is "the client has handed over
its 100th payload", not a wall-clock delay) also ends with exit code 0 and an identical payload set:
296 payloads, 4,154,181,596 B.

**2. Failover detection is ~4.1–4.4 s and the ack `timeout` does not change it.** Addendum 3 moved
`timeout` 14 → 12 and justified it only by the failover run. Round 8 tried 10 (a 4.2 ms retry base
instead of 16.8 ms) and measured no improvement: 4,362 / 4,190 / 4,246 / 4,138 ms across four
configurations (12, 10, 10, 12). Reading the attribute back with `ibv_query_qp` explains it — the
driver reports `timeout = 16` whether 10 or 12 was requested, on both hosts, so the retransmission
budget is not derived from the requested value. The deployed value is back to 12 (no behaviour
change without a gain) and the read-back line stays in the patch so this A/B is not repeated.

Getting below 1 s would need either a smaller `retry_cnt` (trading away loss tolerance) or forcing
the QP into error state as soon as an async `port error` arrives. The latter is *not* a safe
one-liner: a payload may already have landed on the peer with its ACK lost in the link failure, and
re-sending it under the same `seq` is exactly the desync addendum 3 fixed.

**3. Caliber erratum.** Earlier rounds quoted the `RPCDBG2 … | SET=` field as a byte count. It is
milliseconds (`g_rpc_send_us[6]/1000`); `RPCDBG3 calls SET=281 | avg_us SET=17286.5` is the same
number divided by the call count. The SET byte total now has a trustworthy source — the observation
patch — and it is 4,154,181,596 B per run, 98.59 % of the 4,213,511,776 B model file.

**Not proven:** the observation covers `SET_TENSOR` only (`SET_TENSOR_2D`, `GET_TENSOR` and the
response direction carried nothing in these runs); matching hashes prove the transport does not
alter bytes, not that llama.cpp computes the right thing (no golden logits); the matrix does not
pull a rail on every run; and the observer costs ~4 s per run (hashing at ~1 GB/s), so no wall-clock
or token-rate number from these runs is quoted. Striping remains opt-in — turning it on by default
is a behaviour change for the owner to decide.

Evidence: `e3/artifacts/rpc-multirail.md` §11; `e3/state/r8-block{1..6}-{srv,cli}dig.txt`,
`r8-f5-run.txt` + `r8-f{2,5}-{srv,cli}dig.txt` (failover, identical payload digests),
`r8-f{2,3,4,5}-run.txt` (detection times), `r8-f4-run.txt` (driver reports 16 for a requested 10),
`r8-{a,b}-build5.txt` (both ends on the same source shas, 0 build errors).

## Addendum 5 — the response direction has a byte gate too (2026-11-30, round 9)

Addendum 4 closed the request direction and listed two open items: the response direction carried no
gate, and the observer counted 296 SET payloads while the fork's own `RPCDBG3 calls SET=` reported
281. Both are now answered with measurements rather than arithmetic.

**1. `GET_TENSOR` does happen; the counter just cannot see it.** llama.cpp reads logits with
`ggml_backend_tensor_get_async`, which reaches the dispatcher through `send_async`;
`g_rpc_send_n[...]` is only incremented inside `rpc_dispatcher::send`, so every asynchronously
issued command is invisible to it. Measured on the patched build: 17 `GET_TENSOR` responses per run,
201,216 B each (3,420,672 B), all of which appear in the new observer lines and none of which appear
in `RPCDBG3`. The same blind spot is why `GET2D` reads 0 — there it happens to be true, because
`llama-context` only calls the 1-D form.

**2. The gate, and where it sits.** `apply_rpc_tensorhash2.py` hashes the buffer a GET/GET2D
response landed in, inside the dispatcher right after `send_rpc_cmd` returns and before the
completion is signalled — one insertion covers both the synchronous callback and `get_tensor_async`.
The server hashes the `response` vector it is about to put on the wire. Lines gained `dir=` and, on
the client's SET lines, `via=`, so the digest tool compares per direction: a mixed multiset would let
a missing response payload hide behind a request one. Same `fprintf(stderr, …)` rule as addendum 4,
same reason.

**3. Measured.** Three runs with striping on and three with it off: 3/3 each, 13/13 connections on
both rails, zero error lines; 888 SET payloads / 12,462,544,788 B and 51 GET responses /
10,262,016 B, client and server digests identical in both blocks **and between them** — striping
changes the route, not the bytes. A separate three-run block pulls the rail on **every** run (the
loop waits for `LOWER_UP` between runs, so no run starts on a single rail): 3/3 exit code 0, 13/13
connections on both rails, detection 4.16 / 4.29 / 4.22 s, and the same two digests for the third
time. Rail 1 pulled after the client has handed over its 100th payload: exit code 0 both times, same
digests. The second pull held the link down for 14 s, i.e. past the end of the client (link back
18.3 s after the pull, client gone 14.3 s after it), so the entire logits phase crossed the surviving
rail — still byte-identical on both ends.

**4. The 296-vs-281 gap was a snapshot, not a second code path.** `rpc_dbg_report` prints only when
`syncs % 50 == 0`, so the last `RPCDBG3` line is the state at the 200th sync, not at exit.
Line-by-line on one run: 281 SET observer lines *before* that line, 15 SET lines *after* it, and
those 15 are the final eval's per-token inputs (`attn_inp_kq_mask`, `attn_inp_v_idxs`, `out_ids`,
`attn_inp_k_idxs`, `embd`, `inp_pos`). Both numbers are right, in different calibres. No asynchronous
SET exists: `via=sync` on 296 of 296 lines — the "15 went async" hypothesis this round started from
was refuted by its own instrumentation.

**Not proven:** the 2-D observers (`SET_TENSOR_2D`, `GET_TENSOR_2D`) have no measured line behind
them because llama.cpp never calls those; matching digests still mean "the transport does not alter
bytes", not "the numbers are right" (no golden logits); the pull matrix is three runs that each pull
a rail, not thirty; and striping remains opt-in, since 3+3 clean runs plus five pulls is thinner
evidence than addendum 4's 30-run matrix. Which rail the logits actually crossed during the 14 s pull
is inferred from the timestamps, not logged per response.

Evidence: `e3/artifacts/rpc-multirail.md` §12; `e3/state/r9-{a,b}-build.txt` (both ends on the same
source shas, 0 build errors), `r9-block{2,3}-cli.txt` + `r9-srv{2,3}.log` + `r9-k{2,3}-{1,2,3}.log`
(per-direction digests), `r9-f{1,2}-run.txt` (both pulls), `r9-g-run.txt` + `r9-g{1,2,3}.log`
(every run of a 3-run block pulls a rail), `r9-leg1-cli.log` (the 296/281 line-by-line
reconciliation), `r9-tensorhash2.diff`.


## Addendum 6 — striping is the default; and the transport criterion was wrong (2026-11-30, round 10)

Two owner decisions from 2026-11-30 06:5x, recorded here because both change behaviour or a gate.

**1. Striping is on by default.** `rail_for_chunk()` used to read `GGML_RPC_STRIPE` and keep every
payload on the rail the connection arrived on unless the variable was set. It now stripes unless
**`GGML_RPC_NO_STRIPE=1`** (or `GGML_RPC_STRIPE=0`) is set; `GGML_RPC_STRIPE=1` is accepted and is a
no-op. The reason it was opt-in is gone: the give-up bound was one frame too small (addendum 3), and
after the fix two independent gates ran it green — 30 legs / 390 connections with byte-identical
payloads in the request direction (addendum 4), and a striped-vs-unstriped matrix plus five rail
pulls with identical response digests (addendum 5). The off switch is kept because when a link
misbehaves, "one rail, no surprises" is a useful control.

**Deployment state, stated plainly:** this repository now holds the new default, but the two 395s
still run the previous build, i.e. no-stripe. Re-deploying means rebuilding both ends from this tree
and re-running the byte gate; until then any measurement on the boxes is a no-stripe measurement.
Doing it without the gate would mean shipping a changed default on the strength of someone's
afternoon.

**2. `tools/roce` has no stripe switch, and that is the design.** There is nothing in the standalone
library to "turn on": `ops.cpp`'s collectives use `RailSet::staging()`, which picks one rail, because
opening both rails never bought bandwidth on this hardware — T2b measured 27.76 Gb/s with one rail
against 27.58 Gb/s with two (`e3/artifacts/roce-lib.md` §4). Both rails are still opened, monitored
and used for failover. Read the owner decision as "no opt-in flags left to forget", not as "collectives
now stripe"; inventing a striping mode that measurably loses 0.6% would be worse than saying so.

**3. The transport criterion was mis-specified.** The old gate was "1 MiB ≥ 2× TCP". The measured
ratio was 1.77× (`roce-lib.md` §4), and it was never going to reach 2×: the HCA sits on a
**PCIe 3.0 x4** link (`LnkSta x4 (downgraded)`, STATE.md §3), so the ceiling is the slot, not the
wire. The criterion is now **≥1.5× TCP *and* ≥85% of line rate**, where line rate means what
`ib_write_bw` sees on that slot: 27.70–27.82 Gb/s per rail is 88% of the x4 payload rate. Both
halves must be reported together — a TCP leg that is slow for unrelated reasons would otherwise
"pass" the ratio while the RDMA leg is equally slow.

**Not proven:** the striped default has not run on the boxes. What was checked is that the edited
`transport.cpp` compiles: copied to 395-B and built with `g++ -std=c++17 -O2 -c` against the fork's
ggml headers → a 24,096-byte object, zero errors. That proves the lambda-initialised default is valid
C++, not that striping behaves. Note also that `apply_rpc_multirail.py` reports "already patched,
nothing to do" against the deployed file: the block anchors are idempotent, so the new default can only
reach a box by rebuilding from this tree, not by re-running the applier. The revised criterion has been
re-measured once (1 MiB 1.76x and 85.4% of line rate; 8 MiB 1.39x and 87.7%) — see
`e3/artifacts/transport-criterion.md`, private notes tree.

## Addendum 7 — where the collective lives in a scheduled graph, and what a rail pull costs it (2026-11-30, round 11)

Three constraints for the self-hosted runner (M2), measured rather than assumed. Full numbers in
`e3/artifacts/runner-r2b.md`; nothing here changes a default.

**1. `ggml_backend_sched` puts the collective on the CPU, and does not move back.** Registering
`{ROCm0, CPU}` and assigning nothing by hand, the matmul before the allreduce lands on ROCm0, the
collective on the CPU, and **the matmul after it also stays on the CPU** (`n_splits=2, copies=1`).
The scheduler guarantees "it runs"; it does not optimise "it comes back". So a graph that wants the
GPU on both sides of a collective has to say so with `ggml_backend_sched_set_tensor_backend()`. That
is a rule for the R3 patches, not a defect.

**2. The copies are not the cost; the split machinery is.** At a 1 KiB payload the D2H/H2D round trip
is 18 µs and the two copies are 0.5% of the graph; at 8 KiB it is 21 µs / 0.8%. The same graph takes
2.5–3.5 ms under the scheduler against 7 µs (1 KiB) / 1.4 ms (8 KiB) on the CPU alone, and 56–297 µs
with the whole graph on the accelerator. Reading those three numbers together leaves roughly **1 ms
of size-independent scheduler overhead per graph**, on top of one collective (1.4–2.0 ms). Per-layer
tensors in a transformer are KB-sized, so this fixed cost — not bandwidth — is what an R3 design has
to amortise (batch the layer's collectives, or keep the layer graph on one backend).

**3. An error-driven rail pull costs one 2 s stall, and then the stream continues.** A graph containing
one allreduce node, run 20 000 times while `enp101s0` (the data rail; control stayed on `enp101s0d1`)
was physically pulled: `retries=1`, `rails_up=1`, every one of 401 full-payload checks correct, process
rc=0, and the single worst op took **2002–2003 ms** — exactly `kPollSlice` (2 s) in `rail.cpp`, the
completion timeout that turns "no completion" into `TransportError`, which `with_failover()` converts
into `mark_down()` plus a retry on the remaining rail. No second stall followed. The same holds with
the link left down for the rest of the run, so a link flap during the test is not what produced it.

**Consequence worth writing down before R3:** 2 s is a fine bound for a gate and an impossible one for
a decode loop. The poll slice is the thing to revisit (and to make per-operation configurable) before
TP/EP put a collective inside every layer. The `retries`/`rails_up` counters printed by
`comm_op`/`comm_pair` are the evidence channel for that work — a run that shows `retries=0` proves
nothing about failover, which is why `e3/scripts/r2_gate.py survive` fails a run where nothing was
marked down.

**Not proven:** the per-op time of the same 1 MiB collective averaged 0.75, 1.00 and 1.24 ms across
three identical runs; individual ops print 0.43–0.52 ms and the mean is dragged by 2.0–2.8 ms outliers
whose frequency varies. The accounting keeps only avg/max, so "post-failover is slower" and "this run
had more outliers" cannot be separated yet. No claim is made either way; a p50/p99 histogram in
`comm_op` is the missing instrument.

## Addendum 8 — the rail-pull stall is the poll slice, and pinning the consumer silently corrupts (2026-11-30, round 12)

Addendum 7 left two debts: the 2 s completion deadline ("make it configurable before R3 puts a
collective in every layer") and the missing latency distribution. Both are paid here, and the
`set_tensor_backend()` route that addendum 7 §1 proposed as the way to get the GPU on both sides of a
collective turns out to be unusable as-is. Numbers: `e3/artifacts/runner-r2c.md`.

**1. The stall is exactly the deadline — measurably, not by argument.** `RailSet::poll_slice_ns` is now
a field, fed by `ROCE_POLL_SLICE_US` (clamped to 50 µs–60 s) or by `comm_pair --poll-ms`, and used by
`exchange2()`/`write_to()`. Same gate, same 20 000-call loop, same physical pull of `enp101s0`:

| poll slice | worst single call | p50 | p99 | retries / rails_up |
|:--|:--|:--|:--|:--|
| 2 s (old hard-coded) | 2002.4 / 2002.8 ms | — | — | 1 / 1 |
| 200 ms | 202.243 / 202.227 ms | 485 / 488 µs | 2879 / 2912 µs | 1 / 1 |
| 50 ms | 51.984 / 52.018 ms | 484 / 483 µs | 2822 / 2766 µs | 1 / 1 |

All three PASS (401/401 full-payload checks, rc=0). Slope 1, intercept ≈2 ms: **a dead rail costs the
slice, plus one healthy exchange.** The control that makes 50 ms defensible: the identical loop with no
link toggle, 20 000 calls, `retries=0`, worst call 3.2 ms, p99 2.7 ms — a 15× margin, zero spurious
failovers. The runner therefore defaults to **100 ms** (`comm_pair --poll-ms 2000` reproduces the old
behaviour exactly, for comparing against round-11 data), while the `tools/roce` library keeps 2 s: it also
serves one-off bench and bring-up paths where a slow peer is not a dead rail. Re-running `graph`,
`alltoall` and `survive` at the new default: `Z_FNV64 1fcce799edeede7a`, `MAX_REL_ERR 1.09441352e-07`,
`A2AV_VERIFY PASS`, and `max_ms=103.046/103.089` with `retries=1` — i.e. the pull now costs 100 ms, not 2 s.

One trap the same run demonstrated: with the new default the survive loop's `avg_ms` climbed monotonically
from 0.622 to 1.134 ms while p50 stayed at 480 µs and p99 at 2873 µs — the outlier *rate* rose, the typical
call did not. Read through avg, that looks like "it gets slower after a rail was pulled"; the quantiles say
it does not. That is the whole reason addendum 7's missing instrument was worth building.

The reason it is a knob rather than just a smaller constant: `with_failover()` assumes *both* ranks see
the same failure. A slice short enough that one rank times out while the other's completion still lands
leaves the pair with different rails marked down, and the retry waits forever. That is why the lower
bound is measured (§ above) instead of chosen.

**2. p50/p99 exist now, and they settle addendum 7's open question.** `ggml_comm_stat` keeps per-call
samples (128 Ki per tag, overflow counted in `samples_dropped`) and `ggml_comm_report()` prints
p50/p99 plus a pooled `COMM_ALL` row with the p99-worst tag. The 1 MiB collective is bimodal: avg
0.73 ms, p50 0.485 ms, p99 2.9 ms, with ~1/1500 calls at 2.0–2.9 ms. That is what moved the three run
averages in addendum 7, not a slowdown: after the rail was pulled p50 and p99 are unchanged
(485/2879 → 484/2822 µs) and only `max` moved, to the timeout value itself.

**3. `ggml_backend_sched_set_tensor_backend()` gets the layout right and the values wrong.** Pinning
`V` and `z` to ROCm0 before `alloc_graph` gives the intended three-way split
(`n_splits=3`, `z=ROCm0`), and the collective's output buffer still reports `CPU`. The values are
garbage: reading the collective's *own* output back and comparing with `(W0+W1)·x` gives a relative
error of **1.0e7** (vs 2.2e-7 unpinned), and the final `Z` is off by 2.776e9 absolute / 77781 relative
(vs 1.09e-7). Root cause not chased in this round — what is established is that the error is already in
the collective's output, so it is not our transport and not a last-step copy.

Two consequences that shape R3:

- **Both ranks produced bit-identical wrong values** (`Y_FNV64 68d5ed61ee6593bd`, `Z_FNV64
  ae4e3720002af730` on both). Cross-rank digest equality — the criterion used throughout M1 — would
  have passed this. Every R3 gate needs the single-machine CPU reference; agreement between ranks is
  not evidence of correctness.
- **The corrupt arrangement is 22% faster** (2486 vs 3174 µs) and would have been adopted as a win on
  wall clock alone. It also is not a stable measurement: the unpinned arrangement measured 2461 and
  3174 µs on the same graph an hour apart, so sched timings on this box need their variance reduced
  before any "X% faster" claim.

So the R3 position is the fallback addendum 7 §1 already named, promoted from "if the scheduler
misbehaves" to the plan: **explicit D2H/H2D with the layer's collective run on a CPU graph**, or a
root-cause understanding of the copy semantics in the CPU-after-accel split. `set_tensor_backend()` is
not a foundation for TP slicing.

## Addendum 9 — the locked-memory budget is cumulative, and only one box has one (2026-11-30, round 13)

Precondition 5 of the R3 list (`STATE.md` §9.8) — "on 395-A a non-root process cannot even register
3 MiB per rail (`ibv_reg_mr: ENOMEM`), while root registers 1–16 MiB with the same `ulimit -l`, cause
unknown" — is closed. Probe: `e3/scripts/r13_memlock.c`; logs `e3/state/r13-memlock-*.txt`; write-up
`e3/artifacts/r13-gates.md` §7. All numbers measured this round.

**1. The wall is `RLIMIT_MEMLOCK`, counted over the whole process.** On 395-A as `euid=1000` the limit
is 8388608 B (soft = hard), and three independent probes stop at the same 8 MiB:

| probe | result |
|:--|:--|
| `mlock()` anonymous mappings | 1/2/4/6/8 MiB ok (`VmLck` 8192 kB at the top), 9/12/16/32 MiB `ENOMEM` |
| `ibv_reg_mr()` of 1 MiB buffers, back to back | 7 ok, **8th fails** |
| two buffers, the shape of a 2-rail staging allocation | 3 MiB each ok (6 MiB), 4 MiB each ok (8 MiB), **5 MiB each: second fails** (10 MiB) |

**2. Root does not have a bigger limit, it bypasses it.** As root `/proc/self/limits` still says
8388608 bytes, yet `mlock` of 32 MiB succeeds and 64 consecutive 1 MiB MRs (64 MiB) succeed. That is
`CAP_IPC_LOCK`, not a different `ulimit`. The same bypass works for a non-root binary carrying
`setcap cap_ipc_lock+ep` — measured: `mlock` 32 MiB and 64 MiB of MRs as `euid=1000`.

**3. `VmLck` does not count mlx4 MRs.** It stays at 0 while seven 1 MiB MRs are held; only `mlock()`
moves it. That is why the budget cannot be read out of `/proc` and had to be measured by registering
until failure — and why it looked like driver folklore.

**4. Two deployment traps this round found.**

- File capabilities are ignored on `nosuid` mounts. The same probe with `cap_ipc_lock+ep` works from
  `/home/<user>/` and does nothing from `/tmp`, which is `tmpfs rw,nosuid,nodev`. A "just setcap it"
  fix silently does nothing if the binary lives on a nosuid mount.
- `tools/roce/mem.cpp` rounds every staging buffer up to a 2 MiB multiple (`posix_memalign` +
  `aligned`), so `--staging-mib 3` locks 4 MiB per rail and `--staging-mib 5` locks 6 MiB. Budget
  against the rounded value.

**5. The two boxes are not symmetric, and that asymmetry is the risk.**

| box | non-root `RLIMIT_MEMLOCK` | 2 × 8 MiB rails | 2 × 32 MiB rails |
|:--|:--|:--|:--|
| 395-A | 8 MiB (hard limit, cannot be raised from inside) | impossible | impossible |
| 395-B | unlimited | ok | ok |

A larger communication window therefore fails *only* on 395-A, and fails as a silent degradation
(second rail's `ibv_reg_mr` returns `ENOMEM`), which is exactly the shape of the round-6 incident where
rail 2 disappeared. Rule for R3 onward: any window above roughly 3 MiB per rail must run as root or
with `cap_ipc_lock`, and any per-rail buffer count change must be re-budgeted against this table.

**7. The deployed binary demonstrates it, not just the probe.** The same `comm_pair` and the same
command (`--role client --staging-mib 8 --mode idle`, peer started the same way) differ only by uid:
as `euid=1000` on 395-A it prints `comm_pair: transport setup failed: ibv_reg_mr: Cannot allocate
memory` and exits 1 without ever reaching the `INFO` line; as root it reports `rails_up=2`,
`MODE idle OK`, rc=0. The same server command on 395-B as `euid=1000` works, because that box has no
budget. So the gates run under `sudo` for a measured reason, and anything that runs the runner as a
service on 395-A will fail at bring-up while looking like a hardware fault.

**8. Correction to a historical claim.** Round 5/6 recorded "non-root cannot register even 3 MiB per
rail". That does not reproduce with plain MRs — two 3 MiB (and two 4 MiB) buffers both succeed. What
does match the 8 MiB budget is round 6's 24-slot case (6.55 MB per rail, 13.1 MB for two), and only if
that process was non-root (as root, 64 MiB of MRs succeeds here). The honest statement is "the non-root
budget is 8 MiB *cumulative*, and rails × slots can eat it"; why that particular 3 MiB run failed is
still unexplained (the process likely held other locked pages).

## Addendum 10 — a "clean" build is not TCP, and the RPC protocol layer costs ~9 % (2026-11-30, round 14)

G7 — "the RPC/TCP baseline exists" — was still open after round 10, because the deployed `build-k1`
carries the tensor-hash observation patch (~4 s and ~1 GB/s of hashing per leg) and the self-built
multirail transport, so no number taken from it can be called a baseline.

**1. What was built.** A scratch tree from `git archive HEAD` (no `git worktree` entry, no edit to the
deployed tree, so the byte-gate binaries and the rollback copies are untouched), configured CPU-only and
built for the single target `ggml-rpc-server`; a ~90-line probe links the same tree's `libggml-rpc` and
times one synchronous `ggml_backend_tensor_set` / `get` per size. Scripts `e3/scripts/r14_rpc_base.sh`,
`r14_rpc_probe_build.sh`, `r14_rpc_bw.cpp`; logs `e3/state/r14-rpc-*.txt`, `e3/state/r14-g7-*.txt`.

**2. A "clean" build is not a TCP build.** The first probe run — no environment variables — printed
`RDMA probed: dev=… gid=3 RoCEv2 qpn=4439` and `RDMA activated: … mtu=1024 rx_depth=24`. HEAD's
transport already auto-negotiates RDMA (chunk 256 KiB, receive ring 24), so "pristine upstream = TCP"
would have been an unlabelled measurement. Forcing TCP takes `GGML_RPC_NO_RDMA=1`, and the server then
logs `[update_caps] peer does not support RDMA, continuing with TCP`. Any future "TCP baseline" must
show that line in its evidence.

**3. Measured (one rail, server on host-a, client on host-b; best of 5 after one warmup).**

| size | RDMA SET | RDMA GET | RDMA SET/GET GB/s | TCP SET | TCP GET | TCP GET GB/s |
|--:|--:|--:|--:|--:|--:|--:|
| 64 KiB | 34.5 µs | 42.3 µs | 1.90 / 1.55 | 16.4 µs | 72.7 µs | 0.90 |
| 256 KiB | 94.7 µs | 110.3 µs | 2.77 / 2.38 | 34.3 µs | 202.8 µs | 1.29 |
| 1 MiB | 341.2 µs | 374.7 µs | 3.07 / 2.80 | 53.0 µs | 733.6 µs | 1.43 |
| 4 MiB | 1333.9 µs | 1434.2 µs | 3.14 / 2.92 | 186.4 µs | 2995.7 µs | 1.40 |
| 8 MiB | 2704.7 µs | 3323.0 µs | 3.10 / 2.52 | 1607.9 µs | 4512.5 µs | 1.86 |

`data_ok=1` at every size and both transports, `PROBE_DONE bad=0`.

**4. How to read it.**

- **A TCP `SET` is not a bandwidth number.** 1 MiB in 53 µs is 19.8 GB/s, above what the 40 GbE port can
  carry, so the call must return once the bytes sit in the kernel socket buffer; the real delivery shows
  up as back-pressure on the next call. Only the TCP `GET` column is an honest round trip
  (1.43 GB/s ≈ 11.4 Gb/s at 1 MiB).
- **The RDMA leg carries completions in both directions**, so both columns are usable: 1 MiB gives
  3.07 / 2.80 GB/s = 24.6 / 22.4 Gb/s against round 10's raw 26.89 Gb/s at the same size — the RPC
  protocol layer costs about **9 %** at 1 MiB. The serializer is not the bottleneck; the link and the
  x4 PCIe uplink are.
- **The transport criterion is unaffected.** §"Addendum 6" compares raw legs (bare socket vs RDMA);
  this table is the protocol layer and is context, not a gate. The gap between the two is the price of
  the protocol: 15.24 Gb/s bare TCP versus 11.4 Gb/s through the RPC serializer with 256 KiB chunks and
  a single-threaded read loop.

**5. Striping is still source-only, and that is deliberate.** The default flipped in the source in round
10 (Addendum 6) but the deployed pair still runs the old default. Deploying it means rebuilding
`libggml-rpc` on both boxes *and* re-running the byte gate of round 8/9 (30 legs, per-block digests);
shipping a behaviour change without its byte gate would leave the only lossless evidence we have
describing binaries that no longer exist. Round 14 spent its time on G10 and G7 instead. The exact
remaining steps are in `e3/artifacts/r14-gates.md` §8.

**6. Planning fact this round established (transport, not model).** The 78 GiB model transfer could not
use a rail: the rails are point-to-point between host-a and host-b, and the Windows box that holds the
file is not on them. The transfer ran over the SSH/LAN side at a measured 125–127 MB/s (≈1 Gb/s), i.e.
~11 minutes for 83.6 GB. Any future "ship a model and use the rails" plan has to bring the source onto
one of the two boxes first.

## Addendum 11 — stripe-by-default is deployed, and the gate ran on the deployed binaries (2026-11-30, round 15)

Addendum 6 flipped the default in the source; Addendum 10 said why shipping it without its byte gate was
not acceptable. This round did both halves in one go: the file went onto both boxes, the RPC library was
rebuilt, and the byte gate re-ran **on those binaries with no stripe variable set at all**.

**1. The change on the machines.** One file: `ggml/src/ggml-rpc/transport.cpp`, `fd81e34c…` → `c70a62b2…`
(the mirror in `tools/roce/rpc-multirail/`). The diff is the one hunk Addendum 10 measured — 5 lines out,
19 in, all of it the `stripe` switch. Rebuilt `libggml-rpc` on both boxes (the two `.so` files come out
byte-identical, `03280c61…`); `ggml-rpc-server` is dynamically linked and therefore unchanged, the client
`llama-cli` was relinked. Backups before the swap: `transport.cpp.r8fd81`, `ggml-rpc-server.r8`,
`libggml-rpc.so.1.0.0.r8`, so rollback is "restore three files and rebuild", not "reconstruct source".

**2. The gate, on the deployed binaries, without any environment variable.** The pre-flight matters:
`env | grep -E '^(GGML_RPC_|ROCE_)'` was empty on both boxes, so "default" is a checked property here.

| phase | legs | result |
|:--|--:|:--|
| default (no `GGML_RPC_STRIPE`, no `GGML_RPC_NO_STRIPE`) | 30 | 30/30 rc=0, every leg 13/13 two-rail, 0 error lines, both ends match |
| `GGML_RPC_NO_STRIPE=1` | 5 | 5/5 rc=0, same bytes |
| default + rail 1 physically down for 2.5 s mid-payload | 3 | 3/3 rc=0, detection 4203/4261/4355 ms, same bytes |

Per leg, unchanged from Addendum 4/5: **296 `SET_TENSOR` / 4,154,181,596 B + 17 `GET_TENSOR` / 3,420,672 B**.
All 38 legs produce exactly one digest per direction — `e433d20f…` (set) and `9a2b656b…` (get) — and on
every leg the client and server digests are equal, so neither striping nor a rail pull changes a byte.

**3. This is byte-equal to the opt-in build, not merely "also passing".** The observer digest counts
multiplicity, so aggregating exactly three legs has to reproduce Addendum 5's published three-leg group if
the payload stream is the same. It does, character for character, in both directions and on both ends:
`9887db88f8a9c42888e7e7d7e0518dbfad7730a04777b840065a6c90e21ebead` over 888 set lines /
12,462,544,788 B and `53577457141f590b5148af40b4201bd66d159bde666bfd53f97fda4606f2daeb` over 51 get
lines / 10,262,016 B; the three rail-pull legs aggregate to the same pair. The 5-leg `NO_STRIPE` group
aggregates to 1480 set lines / 20,770,907,980 B, the same block totals Addendum 4 reported.

**4. "The default is on" is measured, not read off the source.** Connection counts do not discriminate:
both modes log `transport: RDMA(2 rails)` thirteen times. The HCA receive counters do. Same leg, same
build, no env var: `551,098,206 / 550,992,972` on ports 1/2 (ratio 1.00); with `GGML_RPC_NO_STRIPE=1`:
`1,102,090,089 / 1,089`. The totals are identical (`1,102,091,178` both times) and only the split moves,
which is exactly what striping means and all a counter can honestly support (mlx4 counts in 4-byte words;
do not read them as bytes).

**5. What is deliberately not claimed.** Wall clock is 9.3–13.4 s per leg and includes ~4 s of observer
hashing at ~1 GB/s, so no throughput number is taken from this table; `COMM_STAT` with `calls=1` remains
"this once" (the same graph leg has read 834, 1513 and 8753 µs across rounds). `SET_TENSOR_2D` and
`GET_TENSOR_2D` are still never exercised by `llama-context`. Equal digests mean the transport does not
alter bytes — not that the numerics are right; there is still no golden logits reference.

**6. Scope.** `tools/roce` (the collectives the runner uses) has no stripe switch and is untouched: two
rails do not add bandwidth here (27.76 Gb/s one, 27.58 Gb/s both), so striping is a queueing and
failure-isolation property of the RPC transport only. Per the owner decision the RPC path stays a
reference and fallback; the runner is the target architecture, and this addendum closes the last open
item of that decision that did not need new data.

**7. Rollback.** Runtime: `GGML_RPC_NO_STRIPE=1` (five legs above). Build: restore the three `.r8` files
and rebuild `libggml-rpc` — the gate for the restored binaries is the round 8/9 evidence, which still
describes them.

## Addendum 12 — the R3 foundation is a handoff, and the hop that costs is not the transport (2026-11-30, round 16)

R3 has to run a collective *between* an accel op and its consumer. Addendum 8 killed the scheduler route
(`set_tensor_backend` after a CPU-only op produced values wrong by 1e7 that were bit-identical on both ranks).
That left the documented fallback: stage the collective through host memory by hand. This round built that
fallback as a gate (`comm_pair --mode staged`) before touching any graph in the fork, exactly as
STATE §9.12/§9.13 required. No TP slice, no expert shard, and the fork's graph builder was not modified.

**1. The mechanism that is now the base.** Per rank, per iteration, one explicit hop sequence:
accel `mul_mat` → `ggml_backend_tensor_get` **directly into the CPU tensor the collective node reads** →
the collective as a CPU graph node (`ggml_map_custom1`, unchanged from Addendum 7) →
`ggml_backend_tensor_set` **directly out of that node's output** → accel `mul_mat`. No intermediate host
buffers, so the numbers below are the copies R3 would actually pay.

**2. It passes against a single-machine reference, not against the peer.** Two references are built from the
same fixtures: the CPU one (`z = V·(W0+W1)·x`, the gate) and an accel one (same graph, no collective).
Worst relative error against the CPU reference over four shapes is `2.35e-07` (criterion `1e-3`), the two
ranks report the same `Z_FNV64` on every shape, and both ranks report the same reference digest. The accel
reference exists so that "the numbers match" cannot be an accident of two backends sharing one rounding:
on the 64 KiB shape the staged answer is `1.16e-07` from the accel reference while that reference is
`2.33e-07` from the CPU one, i.e. most of the visible error is the iGPU's F32 reduction order, not the hop.

**3. The budget, and why the obvious reading of it is wrong.** p50 (100 timed iterations, both ends within 5 %):

| payload | D2H | collective | H2D | two matmuls | pipeline |
|--:|--:|--:|--:|--:|--:|
| 1 KiB | 11 µs | 11 µs | 10 µs | 27 µs | 58 µs |
| 16 KiB | 13 µs | 24–32 µs | 16–18 µs | 207–209 µs | 264 µs |
| 64 KiB | 8 µs | **1606 µs** | 60 µs | 269–271 µs | 1980 µs |

The 64 KiB collective is not the transport. The bare transport at 64 KiB is 35 µs (§4), and the same
staged pipeline with the matmuls skipped — same allocations, same copies, same binary — is 35 µs too.
The 1.6 ms appears only when the loop actually executes an accel matmul each iteration, and it appears at a
32 MiB weight but not at 4 MiB (47 µs). **The trigger is executing GPU work in the same process, not
allocating it.** Two candidates remain unseparated (ROCm runtime queue/interrupt handling contending with the
transport's spin-wait completion path; or a copy completion deferred into the next stage), and the three
one-line experiments that separate them are written into `e3/artifacts/r16-gates.md` §4.3. Until they run,
this addendum does not claim a mechanism — only the measurement.

**4. Consequence for how R3 must report.** The per-stage p50s cannot be summed into a layer budget:
the arithmetic sum for the 64 KiB shape is ~310 µs while the pipeline is 1980 µs. R3 must report the whole
pipeline as a distribution (p50/p99) plus the coupling term separately, and never "transport + memcpy".

**5. The negative control, again.** With `--skip-compute` the two ranks still agree
(`Z_FNV64 c8a6259ce7a13383` on both) while the answer is wrong (`EQUAL_WITHIN_FP16 FAIL`). This is
Addendum 8's trap reproduced on purpose: cross-rank digest equality certifies that the transport did not alter
bytes, not that the computation is right. The staged gate therefore compares against the single-machine CPU
reference, and any future gate that only compares the two ranks is not a correctness gate.

**6. The transport size curve now has sub-MiB points** (new `--bench-kib`, 50 runs each, single rail):
p50 18 / 13 / 16 / 22 / 35 / 65 / 111 / 429 µs at 4 / 8 / 16 / 32 / 64 / 128 / 256 / 1024 KiB.
No cliff, 1 MiB = 2.44 GB/s = 70 % of the 3.46 GB/s single-rail line rate. Two caveats are recorded rather
than smoothed: p99 hit ~100 ms at two points (the poller's post-200 µs `sleep_us(50)`, whose real cost is
1–2 ms of timer slack), and the same 1 MiB op read 1.006 ms in round 10 versus 429 µs today, so op-level
means are not comparable across days — the shape is, the magnitude is not.

**7. What is deliberately not claimed.** All copies are measured on an APU where the accel buffer and the
host buffer are the same physical memory; a discrete GPU would pay more. `calls=1` `COMM_STAT` lines are
"this once" — the same 1 KiB graph leg measured 8671, 1461, 105954, 102393, 1571, 349, 1742 and 1291 µs
in seven runs today with identical digests. No throughput conclusion is drawn from the staged pipeline;
the only throughput numbers here are the bench curve. Nothing in this addendum says "TP=2 is faster" — that
question is R3's and it now has a measured reason to be asked as a whole-pipeline question.

## Addendum 13 — the round-16 "coupling" is a bimodal distribution, not the GPU (2026-11-30, round 17)

Addendum 12 left one mandatory item before R3: separate the coupling (a GPU `mul_mat` in the same process
making the following collective ~40x slower), naming three one-line experiments. This round ran them, and
they all came back negative — because the premise was wrong. The 40x was a **sampling artifact of a bimodal
distribution**, and the slow mode has nothing to do with the GPU.

**1. The p50 is not a comparable statistic here.** Same payload (64 KiB/rank), same pair of machines, same
binary, one session: the collective's p50 read **34 µs** in one leg and **1663 µs** in another — 49x, inside
one hour. The distribution is bimodal: a fast peak at 35–50 µs and a slow peak at **2048–2470 µs**
(20 legs, the slow peak moves by <20 %). The fraction of slow calls swings between ~5 % and ~50 %, and p50
flips sides with it. Addendum 12's "p50 1606 µs" and this round's "p50 50 µs" are two samples of the same
distribution. What is comparable is the slow-peak position, the slow-call fraction (estimable from the mean
and the two peaks) and the mean — not the p50, not across days, not across legs.

**2. It is not the GPU.** With `--skip-compute` (buffers still allocated, no `mul_mat` executed) the slow
peak is still there (mean 839 µs, p99 2091 µs). With `--first-probe 50`, which runs 50 collectives *before
the process has ever launched GPU work*, the tail is there too (max 1539 / 4204 µs, p50 35 µs). Both of
Addendum 12's candidates — GPU/runtime threads contending with the spin-wait, and a copy completion deferred
into the next stage — are ruled out by these two legs alone.

**3. It is not the yield path either.** `rail.cpp` yields after 200 µs of hot spinning with a 50 µs
`nanosleep`, and its own comment already says a 1 µs nanosleep really costs 1–2 ms of timer slack on these
boxes — the same order as the slow peak, so this was the first suspect. `ROCE_SPIN_US` (new, default 200 µs =
the old constant, clamped [0, 2 s]) raises that budget to 20 ms, which makes the sleep branch unreachable.
The slow peak survives: p99 2048–2166 µs, mean 458–683 µs.

**4. Nor is it core count, ROCr queues/interrupts, or the CPU pool.** `taskset -c 0-3` (p50 1418/1434,
p99 2230/2254), `taskset -c 0-11` (1446/1465, 2225/2259), `HSA_ENABLE_INTERRUPT=0` (1564/1495, 2242/2232),
`GPU_MAX_HW_QUEUES=1` (1449/1433, 2222/2111) and `--cpu-threads 1` (1404/318 — the two ranks landed on
opposite sides of the median in the same run, which is itself the measurement error this addendum is about).
Pinning made the host work slower (the CPU reference went from 1.1 ms to 23.3 ms on 4 cores) without moving
the slow peak.

**5. What it does correlate with: leaving the transport loop.** `bench` (one allreduce node, 200
back-to-back calls, no accel context) at 64 KiB reads p50 35 µs, **p99 51 µs**, one 1.65 ms outlier in 201.
The same op, same binary, placed between matmul/D2H and H2D/matmul, shows the slow peak in ~40 % of calls.
Across the four gated shapes the slow-call fraction tracks the time the process spends outside the
transport loop: 92 µs → ~5 %, 289 µs → ~22 %, 360–811 µs → ~44–46 %, ~0 → ~0.2 %. The slow peak position
is payload-independent (2.24 ms at 1 KiB, 2.29–2.43 ms at 64 KiB), so it is a fixed-latency event, not a
bandwidth term.

**6. The localising experiment.** New `--double-comm` runs the identical collective twice per iteration,
timing each. First: p50 **52 µs**, mean 860 µs, p99 2247 µs. Second, immediately after the first
`synchronize`: p50 **34 µs**, mean 450 µs, p99 2112 µs. The slow peak attaches to the first re-entry into
the transport path after host work; the immediate repeat is ~35 µs. So the cost is **entering**, not
moving bytes — and no knob tried here moves it.

**7. What is deliberately not claimed.** No mechanism is named. The next measurement is paired timestamps on
the send/completion path (`post_ns` → first CQE) per rank, because the remaining question is whether the
post is late (host side) or the completion is late (NIC/PCIe side), and no environment variable can answer
that. Nothing here says TP=2 is or is not faster.

**8. Consequences that are now binding.**
- R3 must report the collective as {fast peak, slow peak, slow-call fraction, mean, p99}. A single p50
  is not admissible, and per-stage p50s still must not be summed (Addendum 12 §4).
- The correctness criterion is unchanged and re-proved a third time: `--skip-compute` produced
  `Z_FNV64 c8a6259ce7a13383` **identical on both ranks** with `MAX_REL_ERR 1`. Cross-rank digest equality
  is never a correctness gate; the single-machine CPU reference is.
- Defaults did not change: `ROCE_SPIN_US` unset = 200 µs = the previous literal, and all new `comm_pair`
  flags are opt-in. The four-shape staged gate on the final binary reproduces Addendum 12's digests
  byte for byte (`c851900768bcad79`, `77fb377c9e8705e2`, `ff600f28960f4e6a`, `c47bda5e783771ba`) and the
  1 KiB / 16 KiB p50s exactly (58 / 264 µs).

## Addendum 14 — the slow peak is an RNR retry, and `min_rnr_timer` is its quantum (2026-11-30, round 18)

Addendum 13's closing item was the paired timestamps. They are in (`tools/roce/lat.{h,cpp}`, env-gated
`ROCE_LAT_HIST`, off by default), they split one `exchange2()` into pre-post / send-completion /
recv-completion, and they name the mechanism: the sender's packet reaches a receiver whose RECV WQE the NIC
has not picked up yet, the receiver answers RNR NAK, and the retry is quantised by the receiver's
`min_rnr_timer`. That timer is the ~2 ms.

**1. The post is not late.** `exch_pre` — entry into `exchange2()` to both WRs posted — is p50 **0.1 µs**,
max 3.4 µs, on both ranks, in every leg. Whatever costs milliseconds happens after the doorbell. This closes
the last "host side" candidate Addendum 13 left open.

**2. The cost sits on the other rank's message.** The two completions of one exchange are attributed by
`wc.opcode`, not by wait order (they share a CQ, so the first `wait_one()` can reap either; the first version
of this instrumentation mislabelled them, and `LATORDER first=…` now prints the order per call). In a typical
slow call, rank A reports `exch_send 2208.8 µs` while rank B reports `exch_recv 2208.8 µs`: the *same*
hardware event, seen from both ends, and it is the arrival of A's message at B that took 2.2 ms.
The fast intervals are 28–42 µs on both ends, i.e. an exchange that does not hit this path is two one-way
latencies.

**3. Only one knob is needed to move it.** Same binary, same command, same minute, both ends given
`ROCE_MIN_RNR=N` (new, default 12 = the literal that was there since round 5):

| timer | ms per RNR wait (IBTA table) | rank A `exch_all` p50 / p99 / mean | rank B p50 / p99 / mean | `COMM_STAT` avg A / B |
|:--|--:|:--|:--|:--|
| 12 | 0.64 | 1657 / 2222 / 1111 | 1703 / 10730 / 1465 | 1116 / 1471 |
| 9 | 0.24 | 541 / 768 / 418 | 546 / 782 / 422 | 431 / 434 |
| 1 | 0.01 | 46 / 446 / 119 | 46 / 18747 / 728 | 125 / 734 |

The slow peak moves with the timer (1.4–2.4 ms → 0.45–0.78 ms → gone, leaving ≤0.45 ms), the digests and
the fp16 check are unchanged, and each rung was run twice (the 0.01 ms rung: means 119/728 and 290/124).
The 4.7–32 ms single points that appear in every leg are a different, timer-independent event and are not
part of the slow peak.

**4. What is inferred and what is measured.** Measured: the four intervals above, the timer's effect, the
zero error counters, the unchanged outputs. Inferred: the retry count (2–4 at 0.64 ms) and *why* the WQE is
not visible — either the peer's NIC has not fetched it yet or the two ranks enter the collective ~milliseconds
apart. Separating those two needs synchronised clocks across the two boxes, which this round did not build.
The port counters cannot help: a full leg moves only `port_rcv_data`/`port_xmit_data` (42 counters read
before and after), every error counter stays at zero, and mlx4 does not expose RNr retries to sysfs.

**5. `rnr_retry = 7` is why the small timer is safe here.** IBTA defines 7 as "retry indefinitely", so
shrinking the wait from 0.64 ms to 0.01 ms does not risk exhausting a retry budget — 31 calls per leg, zero
errors, both rungs. This is a *configuration* fact of this transport, not a property of RoCE in general: a
deployment with a finite `rnr_retry` would need to re-check it.

**6. It also bites in a hot loop, and there is a second quantiser.** Round 17 wrote that 200 back-to-back
calls show no slow peak; that holds at 64 KiB but not at 1 MiB. `bench` (one allreduce node, 1 MiB, 200
back-to-back calls) on this binary:

| knobs | p50 | p99 | mean | GB/s (payload / mean wall clock) |
|:--|--:|--:|--:|--:|
| defaults (12, spin 200 us) | 439 | 2679 / 2701 | 849 / 843 | 1.246 |
| `ROCE_MIN_RNR=1` | 470 / 472 | 920 / 858 | 496 / 490 | 2.144 |
| `ROCE_MIN_RNR=1` + `ROCE_SPIN_US=2000` | 427 | 479 / 478 | 443 / 434 | **2.423** |

The p50 barely moves (439 -> 427); what collapses is the tail, and "bandwidth" here is payload over the mean
wall clock, so the headline is "the same op averaged over 200 calls is 1.94x faster", not "one transfer got
faster" — the single transfer is 340-400 us throughout. The two tails are two different quantisers:
`min_rnr_timer` (0.64 ms steps) and the `sleep_us(50)` inside `poll_one` after 200 us of spinning (the 1-2 ms
timer slack of Addendum 13). The price of the second knob is real: up to 2 ms of spinning per wait, which is
wasted CPU when a layer has a lot of host work between collectives, so R3 should pick 500-1000 us *after*
measuring that layer's host time, not 2000.

**7. Consequences now binding for R3.**
- A per-layer collective budget must state which `min_rnr_timer` it was measured with. At the shipped default
  (12) the cost is "entry skew rounded up to 0.64 ms multiples", measured 1.4–2.4 ms; at 1 it is 45–450 µs.
  Quoting one number without the other is a false statement about TP=2.
- The five-part report from Addendum 13 still stands ({fast peak, slow peak, slow fraction, mean, p99}), now
  with an explicit outlier rule: the 4.7–32 ms single points are not the slow peak.
- Correctness still means the single-machine CPU reference. The four-shape staged gate on this round's binary
  reproduces Addenda 12/13's digests byte for byte, which is also the proof that the timestamp module changes
  nothing when it is off.
- Defaults are unchanged: `ROCE_LAT_HIST` off, `ROCE_MIN_RNR` 12, `ROCE_RNR_RETRY` 7.

## Addendum 15 — the slow peak becomes a count, and the R3 profile is half-adopted (2026-11-30, round 19)

Addendum 14 left two jobs: make the slow peak readable per layer, and pick the `tools/roce` settings R3
will run with *after* re-measuring them on the pipeline shape rather than on the 1 MiB hot loop. Both are
done; the second one comes back with a split verdict.

**1. `COMM_SLOW_US` turns the peak into a counter.** A collective's distribution here is bimodal, and the
existing row (`calls/bytes/avg/p50/p99/max`) cannot say *how much* of a layer landed in the peak. With
`COMM_SLOW_US=<us>` set, each tag also counts calls at or over the threshold (`slow`, `slow_total_us` — a
counter, so it survives the sample cap) and `ggml_comm_report()` prints one `COMM_SLOW` row per tag plus
`COMM_SLOW_ALL`. Off by default: no env var means no new row, and the `COMM_STAT` line is byte-identical to
the previous rounds' — proven by the four-shape staged gate reproducing Round 16/17/18 digests
(`c851900768bcad79` / `77fb377c9e8705e2` / `ff600f28960f4e6a` / `c47bda5e783771ba`) on the new binary.

**2. The census tracks the timer knob exactly.** Staged 512x16384x256 (65,536 B/rank), `--iters 100`
(= 101 calls including one untimed warm-up), threshold 500 µs, both ends under the same environment:

| tier | slow / calls A | slow / calls B | comm p50 A/B | comm p99 A/B | comm mean A/B |
|:--|:--|:--|--:|--:|--:|
| default (timer 12 = 0.64 ms) | **45 / 101** | **45 / 101** | 50 / 50 | 2346 / 2344 | 1015 / 848 |
| `ROCE_MIN_RNR=1` (0.01 ms) | 0 / 101 | 1 / 101 | 51 / 57 | 286 / 462 | 123 / 191 |
| + `ROCE_SPIN_US=500` | 2 / 101 | 1 / 101 | 56 / 55 | 528 / 381 | 282 / 137 |
| + `ROCE_SPIN_US=1000` | 1 / 101 | 0 / 101 | 49 / 42 | 324 / 343 | 199 / 117 |

Both ranks report the same 45 slow calls at the default tier — the counting form of Addendum 14's "both ends
report the same event". After the timer drops, what is left in the census is the timer-independent single
point (6.2 ms on B, 15.1 ms on A), and `slow_total_us` makes that visible: it equals the single point itself
rather than a sum of peak calls. The default tier is not a small penalty: 100,123 / 83,357 µs of slow calls
out of 102,525 / 85,688 µs of total call time, i.e. 97.7 % / 97.3 % of the collective's wall time sits in
the peak.

**3. Verdict on the R3 profile: adopt `ROCE_MIN_RNR=1`, do not adopt the spin.** On the staged pipeline the
timer is the only knob with a directional effect (44.6 % slow -> 0-1 %, comm mean 1015/848 -> 123/191 µs).
`ROCE_SPIN_US=500/1000` moves the mean to 282/137 and 199/117 µs, which is inside the single-point noise of
these legs and has no consistent direction: the 1 MiB hot loop's 1.246 -> 2.423 GB/s does **not** transfer to
a pipeline whose waits are 35-60 µs. R3 therefore runs with `ROCE_MIN_RNR=1` and the shipping spin default
of 200 µs, and that pair — plus the timer value — must be quoted in every per-layer budget.

**4. The compiled default is untouched, deliberately.** `rail.cpp` still ships `min_rnr_timer = 12`. The
0.01 ms rung is safe only because this deployment has `rnr_retry = 7` (IBTA: retry indefinitely), as
Addendum 14 §5 says; baking a 0.01 ms default into the library would hand that risk to any deployment with a
finite retry budget. The R3 profile is an environment pair, not a new default.

**5. Two gate bugs/loopholes closed.** `r2_gate.py --expect-fail` used to invert the numerics check but not
the exit-code check, so the negative control reported `OVERALL FAIL` for producing exactly the failure it
asked for; it now requires `RUN_RC 1` there and `RUN_RC 0` on real gates. The negative control itself was
re-run and reproduces Addendum 8's trap for the third time: both ranks report `Z_FNV64 c8a6259ce7a13383`,
the numerics are `MAX_REL_ERR 1`. Two R2 gaps from round 11 were also re-run: `--swap-rails` (data over
`enp101s0d1`) and a role swap (B is client/rank 0, A is server/rank 1) both return `ff600f28960f4e6a` with
`2.32604985e-07`, identical to the default leg.

**6. One open corner.** The census counts the warm-up call, so in R3 each layer's *first* call will look
worse than the layer's steady state. Round 20 has to decide explicitly: skip the first call per layer, or
report it as a separate row. Mixing them silently is the kind of number this repository does not accept.

## Addendum 16 — the census is split into two bands, and the warm-up gets its own column (2026-11-30, round 20)

Addendum 15 §6 left exactly one open corner: the slow-peak census counted the warm-up call, so in R3 every
layer's *first* collective would look worse than that layer's steady state, and "skip it or report it
separately" had to be decided explicitly rather than silently mixed. This round decides it, and while
doing so finds that the census percentage itself is not a stable number.

**1. What changed, all inside `comm_op`.** Per tag: `first_calls` / `first_us` (the tag's first call, timed
on its own), and the slow census split at `COMM_SLOW_OUT_US` (default 3000 us) into `peak` and `out`. The
existing `slow_calls` / `slow_total_us` keep their round-19 meaning — they still include the first call — so
round 19's numbers stay comparable; the number to report is `slow_ex_first = slow - (first_us >= threshold)`
and both terms are printed. The band edge is clamped to strictly above the threshold, so `peak + out == slow`
holds on every row. `COMM_SLOW_ALL` also carries `first_slow_tags`, i.e. how many tags had their warm-up land
in the peak. With `COMM_SLOW_US` unset there is no new line and the `COMM_STAT` field list is unchanged
(checked mechanically, not asserted: 10 logs with zero census rows and three field-list comparisons against
round 19's artifacts).

**2. The warm-up is the client's, and it is 15-23 ms.** Four legs on the same shape (512×16384×256,
65,536 B/rank, 101 calls, threshold 500 us): rank 0's `first_us` reads 22667, 15129, 1487 and 16904 us while
rank 1's reads 814, 1176, 472 and 145 us. That asymmetry matters for R3: the first collective of a layer is
expensive on the client side even when `min_rnr_timer` is 1 (16904 us), which is consistent with Addendum 13
§5 and 14 §2 — it is the cost of re-entering the transport path, not an RNR artifact. After subtracting the
first call, the two ranks agree: 61/61, 50/50, 0/0 (and 61/60 in the leg where rank 1's 472 us warm-up was
below the threshold anyway — which `first_slow_tags` reports).

**3. The band edge is a knob, not a label.** Moving `COMM_SLOW_OUT_US` from 3000 to 1000 on the same
timer-12 profile moves the same calls from `peak` to `out` (61·1 -> 0·62 on rank 0, 62·0 -> 0·61 on rank 1).
The 3 ms default is chosen from Addendum 14/15's peak positions (1.4-2.4 ms at timer 12, 45-450 us at
timer 1) and the 6.2-15.1 ms single points, not measured as a property of anything.

**4. Negative result: the percentage is run-dependent.** Same shape, same binary, same minute, default
profile: `slow` = 62 of 101, then 51 of 101 on a repeat; round 19 measured 45. Both ranks agree *within* a
run (62 = 62, 51 = 51), and switching `min_rnr_timer` to 1 drops it to 0-1 — those two facts are the
evidence. The absolute share is not comparable across legs, exactly as Addendum 13 §1 said about p50. R3
must therefore quote the test instant with every per-layer budget, and must not put percentages from
different instants next to each other.

**5. Rule for R3, decided here.** One tag per layer (`blk.3.attn`), and each layer reports
`{first_us, slow, slow_ex_first, peak, out, mean, p99}` with `ROCE_MIN_RNR=1`, `ROCE_SPIN_US` at its
shipping default, `COMM_SLOW_US=500` and `COMM_SLOW_OUT_US=3000`. The first call is neither skipped nor
folded into `slow_pct`; it is printed, because "one 15-23 ms call per layer on rank 0" is itself a budget
line for TP=2. The correctness criterion stays the single-machine CPU reference — the cross-rank digest
agreement is demonstrably not a correctness criterion (Addendum 8).

## Addendum 17 — the baseline R3 inherits is not one binary, so the preconditions become a checklist (2026-11-30, round 21)

Round 21 changed no code. Its job was to freeze the ground R3 will stand on and to say, in checkable terms,
what "ready" means — because the last four rounds each discovered that something previously believed was not
true, and Addendum 16 left R3's start line split across five sections. Two things came out of the freeze: the
CPU side of the two boxes is one build, the accelerator side is not; and every R3 precondition is now a
command with an expected output rather than a sentence.

**1. The two ends' CPU libraries are byte-identical; the accelerator library is not.** Measured this round on
the deployed `build-k1/bin` (both trees at `79c69f4b…`, detached HEAD):

| artifact | 395-A | 395-B |
|:--|:--|:--|
| `libllama.so.1.0.0` | `c3bca467…26e9f` | same |
| `libggml.so.1.0.0` | `8d2c4650…30d6a` | same |
| `libggml-base.so.1.0.0` | `d99a4ca9…ae15d` | same |
| `libggml-cpu.so.1.0.0` | `ae88f99a…a5d697` | same |
| `libggml-hip.so.1.0.0` | `0be4f673…ba949e8` (85,997,472 B) | `2d57b80f…afe7b7f` (85,997,064 B) — **differs** |
| `libggml-rpc.so.1.0.0` | `03280c61…65c9e9` | same (the stripe-by-default build) |
| `llama-completion` | `19a02531…7500e17` | same (the R1 oracle) |
| `llama-cli` | `83d70cca…d513146` (1,362,584 B) | `19ccc250…7ef7fa5` (1,542,200 B) — differs |

Same compiler string (`AMD clang 24.0.0git`, `bdc35841c97f…`), same sampled CMake keys (`AMDGPU_TARGETS=gfx1151`,
`GGML_CUDA:BOOL=OFF`, `GGML_CUDA_FA=ON`), and a 408-byte delta in `libggml-hip`. The cause was not
investigated and does not need to be: what matters for R3 is that "both ends run the same build" is true for
`comm_pair`, `runner` and the CPU libraries and false for the HIP backend and the CLI. A TP=2 speedup
measured across these two boxes compares two slightly different accelerators. It also means an
accel-vs-accel digest match still cannot stand in for a correctness gate — the rule in Addendum 8/12/15 holds
for a second, independent reason.

**2. The freeze's measured state.** R1 reproduces for the ninth time (round 10 first, then rounds 13/14/15/16/17/18/20; round 19 skipped) on the same un-rebuilt `runner`
(`f99c9513…7e30`): text `eee3ff50…4b85`, 120 B, run 1 == run 2, 32/32 token ids equal to the re-tokenised CLI
text, CLI 2 trailing newlines longer. The R2 staged gate reproduces all **eight** numbers of Addendum 12/15/16
for the fourth consecutive round (digests `c851900768bcad79` / `77fb377c9e8705e2` / `ff600f28960f4e6a` /
`c47bda5e783771ba`, max relative errors 1.09441352e-07 / 2.31342836e-07 / 2.32604985e-07 / 2.35320418e-07),
`graph` stays at `1fcce799edeede7a`, and `alltoallv` passes on asymmetric counts. D2H this round: 7 us at
64 KiB, 35 us at 1 MiB (29.96 GB/s), 587 us at 16 MiB (28.58 GB/s); in the 64 KiB pipeline the copies are
8 + 34 us p50 against a comm p50 of 50 us and p99 of 2235 us.

**3. What "ready for R3" means, as a checklist.** Each item below was verified this round; a future round
that finds any of them false must stop and say so rather than proceed.

- Tree: both ends `79c69f4b…`; on 395-B, 13 of the 14 changed tracked files match the `.pre-r3` backup and the
  only DIFF is `ggml/src/ggml-rpc/transport.cpp` (round 15's deployment); 395-A carries one extra deletion,
  `build-xcframework.sh` (` D`), so it reads 13 of 15 — both diffs are accounted for, and "13/14 SAME" is a
  per-box statement, not a pair-wide one. Rollback point is `.pre-r3b`, never `git checkout`/`stash` inside
  the tree.
- Instrumentation: one tag per layer, `{first_us, slow, slow_ex_first, peak, out, mean, p99}`, with
  `ROCE_MIN_RNR=1`, spin default 200 us, `COMM_SLOW_US=500`, `COMM_SLOW_OUT_US=3000`, and the test instant.
- Accounting: never sum stage p50s (Addendum 12); a `calls=1` `COMM_STAT` is one reading, not a rate; mean is
  reported next to p50/p99 because warm-up and the slow peak both land in it (this round's 64 KiB comm mean is
  839 us against a 50 us p50).
- Correctness: single-machine CPU reference with fp16 tolerance, negative control must also invert the exit
  code.
- Engineering: `poll_slice` default 100 ms for `comm_pair` (a rail pull costs exactly this); 395-A's non-root
  memlock is 8 MiB cumulative, so `--staging-mib 8` fails there without root; `min_rnr_timer` stays 12 at
  compile time and R3 sets `ROCE_MIN_RNR=1` at run time; R4's hotness ledger must come from `build_hotness`.
- Known-open: rank 0 pays a 15-23 ms first call per layer; slow-peak share is not comparable across legs
  (45/51/62 on one shape in one day); the HIP library delta above.

**4. What this round did not do.** R3's graph patch (`build_attn_*` / `build_moe_ffn`) and R4's expert sharding
are still untouched; G12 still waits on a human answer about whether a sixth shard exists (five shards carry
1042 of the declared 1043 tensors, and the publication-side manifest lists five), so "two-machine `-n 64`
produces Chinese" cannot even reach the load. The mobile SSD the owner mentioned is, for the eleventh
read-only pass, not attached to 395-A: no non-NVMe block device, no USB storage in `lsusb`, no dmesg hit —
nothing was mounted, nothing formatted, no byte on that disk was touched.

## Addendum 18 — the TP slice is exact per layer, and the ids still diverge (2026-11-30, round 22)

R3 finally has code: the fork's graph builds `build_attn_out_tp()` in place of the attention *output*
projection, and the runner drives it. This addendum records the design and the first end-to-end numbers,
including the part that does not pass.

**1. Where the collective sits.** The split is by head, but not by touching Q/K/V: `wo` has one row per
input channel, and the input channels are exactly heads × head_dim, so rank `r` takes rows
`[r·n/world, (r+1)·n/world)` of `wo` and the same head range of the attention output, multiplies, and the
AllReduce(SUM) after it is the projection. This keeps the attention math itself untouched (still full heads
on every rank), which is what makes the slice auditable: a wrong slice shows up as a wrong projection, not as
a plausible-looking attention with the wrong number of heads. `n_local % n_embd_head == 0` is checked per
layer, and a split that is not a whole number of heads is refused rather than fudged.

The graph must not depend on `tools/roce` (`§0.5`: the transport belongs to the runner), so libllama exposes
`llama_tp_configure(world, rank, no_comm, fn, user)` and calls the caller's callback to get its AllReduce.
With `world <= 1`, or no callback, `build_attn_out_tp()` is literally `build_lora_mm()` — the single-machine
reference runs the same binary and the same code path, so "TP vs reference" is one program compared with
itself. Tag lifetime is a per-layer heap string (`blk.N.attn_tp`), not a `std::vector<std::string>`: the
collective holds that pointer for as long as the graph can execute, and a growing vector moves SSO buffers.

**2. Measured, first end-to-end run.** olMoE `q4_k_m` on both boxes at the same path, `--ngl 0`,
`ROCE_MIN_RNR=1`, `-n 16`, greedy, one leg each; both ends' `runner` and `libllama` are byte-identical
(`e9e939c9…` / `6ee9a205…`).

| leg | ids FNV64 | tok/s | p50 / p99 ms | collectives |
|:--|:--|--:|--:|:--|
| reference, world=1 | `48ed5e045be53d2f` | 125.4 | 7.640 / 9.349 | none |
| TP=2, sliced + AllReduce | `81adc6af9ac83e56` | 118.2 | 8.122 / 10.464 | 256 calls / 2,621,440 B |
| TP=2, `--tp-no-comm` | A `d6cb76aad2e0eadf`, B `612f4095add227f6` | 125.2 / 128.8 | 7.718 / 9.001 | none |

The byte count is checkable: 16 layers × (40,960 B for the 5-token prompt + 15 × 8,192 B) = 2,621,440 B
exactly. Both ranks report the same ids and the same `TEXT_FNV64` (the AllReduce result is bit-identical on
both), and the negative control is not vacuous: with the collective off, the two ranks do not even agree with
each other. p99 on 15 samples is the maximum and is read as such.

**3. The part that does not pass: ids agree for 9 of 16 tokens.** The 10th token flips at a near tie —
the reference's step 9 top-1 is 2077 at 16.753103 and top-2 is 11491 at 16.687700, a margin of 0.0654. But
the per-layer measuring stick (`TP_DEBUG=1` builds the *unsliced* projection into the same graph and compares
it with the AllReduced split at execution time) says the slice itself is not the problem:

| quantity (256 = 16 layers × 16 graph executions) | value |
|:--|:--|
| relative gap, split+AllReduce vs unsliced projection | 4.4e-09 … 4.8e-07 |
| fp16 tolerance for comparison | 4.9e-04 |

So every layer's split reproduces the unsliced projection to fp32 reduction order — three orders of
magnitude below fp16. The end-to-end logits, however, move by a **median** of 3.9e-02 at step 0 (scale 13.7;
49,645 of 50,304 logits above 1e-3). Both can only be true if something *discrete* is flipped by a 1e-7
perturbation, and MoE routing argmax is the obvious candidate; that inference is **not yet proven**. A
`MOE_TRACE` comparison (316 shared decisions, 132 differing, first at layer 0 / token_pos 14 with a 0.0189
weight gap that a 1e-7 nudge cannot explain) is **not admissible as evidence**: `token_pos` restarts every
graph execution, so `(layer, token_pos)` collides across steps and the comparison mixes different steps. The
fix is to key the trace by step (`-n 1` for a single decode) and re-run it; that is the first experiment of
round 23.

**4. Consequence for the criterion.** "Ids equal" is currently unattainable by a TP=2 that is mathematically
correct to 1e-7, if a router tie flips. Either the criterion becomes "logits within fp16 tolerance" (with the
per-layer stick in the gate), or the split must make routing decisions *bit-identical* between ranks — e.g.
exchange router logits before the top-k, or break near ties deterministically. Both are round-23 decisions;
until then this addendum records the numbers, not a pass.

**5. Phase 0 in the same round.** Both boxes rebuilt `git archive HEAD` + the moe-trace patch at the same
absolute path with the same flags: `libllama`, `libggml`, `libggml-base`, `libggml-cpu`, `libggml-rpc` and
`llama-completion` come out byte-identical, while `libggml-hip` still differs by 256 B and `llama-cli` by
179,616 B. Same-machine rebuilds reproduce each machine's hash exactly, so the residual delta is
machine-bound, not build history — the round-21 question ("which build made this") now has an answer for
every library except the HIP one, which stays open with its section-level deltas recorded
(`e3/state/r22-phase0-hashes.txt`).


## Addendum 19 — the slice axis decides whether the ids survive; router flips are a symptom, not the cause (2026-11-30, round 23)

Addendum 18 left a contradiction: the slice was exact to 1e-7 per layer, the greedy ids still diverged after 9
tokens, and the explanation offered (a router argmax flipped by that 1e-7) could not be proven because the trace
was keyed wrongly. This round closes it the other way: it makes the slice **bit-exact**, and it re-runs the trace
on keys that can be trusted. The router is not the cause; re-associating a dot product is.

**1. Two axes, and only one of them is free.** The attention output projection `wo` has two head-shaped axes, and
they are not interchangeable:

| mode | split | collective | per-dot-product arithmetic |
|:--|:--|:--|:--|
| 0 `input` (addendum 18) | head rows of the attention *output* (dimension `ne[0]`) | AllReduce(SUM) of partial sums | **changed**: full = one f32 sum over n inputs, slice = two f32 sums over n/2 plus an add |
| 1 `output` (this round) | head rows of the *hidden dimension* (dimension `ne[1]`) | AllGather of complete dot products | **unchanged**: every output channel is computed by one rank from all n inputs, same weights, same kernel |

Mode 1 is expressed with the AllReduce the runner already had: each rank fills its own channel block and leaves
zeros in everyone else's, so the sum over ranks *is* the gather (`x + 0 == x` exactly). That keeps one collective
operator, one transport call site, and no new protocol. `llama_tp_configure()` grew a `mode` argument;
`--tp-split input|output` selects it. `--tp-no-slice` is new plumbing control: transport connected, graph
untouched (`world=1` to the hook), so "the pipe disturbed the numbers" gets its own run instead of being inferred.

**2. Mode 1 is bit-exact, measured.** Both boxes rebuilt from the same tree; `runner` `1c299093…` and `libllama`
`d9aa5376…` byte-identical on both ends, `libggml-hip` **still not** (`2bcee880…` 83,676,560 B on A vs
`38fad2dd…` 83,676,304 B on B — the same 256 B machine-bound delta as addendum 18 §5). olMoE `q4_k_m`, `--ngl 0`,
`ROCE_MIN_RNR=1`, `--staging-mib 1`, `-n 16`, greedy; all numbers below are CPU-only, so the HIP delta does not
enter them.

| quantity | mode 0 `input` | mode 1 `output` |
|:--|:--|:--|
| `TP_DEBUG` rows with a nonzero gap (256 = 16 layers × 16 executions) | 256 / 256, rel up to **4.798e-07** | **0 / 256**, `ndiff=0` on all 10,240 elements |
| logits vs single-machine reference (3,219,456 B dump) | differs from byte 1 | **byte-identical** |
| ids FNV64 | `81adc6af9ac83e56` (9/16 tokens) | **`48ed5e045be53d2f` = the reference**, 16/16 |
| router decisions vs reference (188 = 16 layers × 11.75 positions, `-n 8`) | 5 differ in expert set, 30 differ in order | **0 differ** |

Id FNV64 is the same value addendum 18 recorded for the single-machine run, so "the reference" is stable across
rounds. The criterion asked for ids within fp16 tolerance; what came out is stronger — identical ids and a
byte-identical logit dump.

**3. The negative controls both bite.** `--tp-no-comm` on mode 1: rank 0 keeps channels `[0,1024)` and zeros
`[1024,2048)`, rank 1 the mirror, so the two ranks produce *different* wrong answers (A `0488b09024c2de03`,
B `d0b79eb00cfab0b2`), `COMM_OPS calls=0`, and neither is the reference. `--tp-no-slice` on two ranks: transport
up, `COMM_OPS calls=0`, ids and logits **byte-identical to the reference** — the plumbing is innocent, which is
what makes the mode-0 difference attributable to the axis and not to "TP disturbs things".

**4. The trace, re-keyed, refutes the addendum-18 hypothesis.** `llama-moe-trace.h` now also emits `step` (the
0-based ubatch index), so a decision is keyed `(step, layer, token_pos)` and a comparison cannot mix steps. The
earlier "132 of 316 decisions differ, first at layer 0 / token_pos 14" was an artifact of the old key: with
`-n 8` the comparable population is 188 decisions and the picture is different —

| measure | value |
|:--|:--|
| decisions compared (`-n 8`, ref vs mode 0) | 188 |
| differing in *expert set* | **5**, first at `(step 5, layer 15, pos 9)` |
| differing only in *top-k order* | 30 (first at `(step 0, layer 15, pos 4)`: experts 45 and 7 swap, weights 0.045170 / 0.044314) |
| max gate-weight drift by layer | 1.0e-06 (l0–l1) → 7.2e-05 (l2) → 6.1e-04 (l3) → 2.1e-03…6.3e-03 (l4–l15) |

So no routing decision at layer 0 changed; the router set stays identical through step 4 entirely, and the first
set change is in the **last** layer at the sixth ubatch. What happens instead is monotone growth: a 1e-7 change in
one projection becomes 1e-6 in the layer-1 gate weights, 7e-5 by layer 2, ~1e-3 from layer 3 on, and 2e-02
relative in the final logits — a factor of ~10^5 across 15 layers at roughly x60 per layer early on. The router is
an amplifier of that growth, not its origin; "a near tie flipped" was the wrong description of a continuous
divergence, and the ids' 9/16 agreement was the tail of it.

**5. A rail deadline, not a lost message.** Three of fifteen runs this round aborted with
`terminate called after throwing roce::TransportError: completion timeout on rail enp101s0d1`. The mechanism is
in the numbers that did complete: `COMM_ALL` reports `max_us=93,089` on the run's **first** collective
(`blk.0.attn_tp`; also 39,273 µs and 17,446 µs in other runs), against a `poll_slice_ns` deadline of 100,000 µs
(`rail.cpp` `wait_one`). The first entry into the collective after model load is the expensive one — round 20
measured the same 15–23 ms warm-up on rank 0 — and this round measured it close enough to the deadline that an
unlucky run crosses it. With `--tp-poll-ms 500` the identical run passes (125.6 tok/s, p50 7.900 / p99 8.761 ms,
ids and logits still the reference). The abort is therefore a deadline setting on a warm-up cost, not a transport
defect; `allreduce_cb()` now prints `COMM_FAIL tag=… bytes=… polls_us=… what=…` before the abort so a future
occurrence names its layer instead of looking anonymous. Raising the default is left open: 100 ms is the
dead-rail detector round 12 wanted, and a first-call exception would be the smaller change.

**6. Cost, stated as a cost.** Per-token collectives are 16 (one per layer), payload 8,192 B each in mode 1
(the full two-rank gather, i.e. 2x the bytes mode 0 needs for the same layer). `COMM_ALL` p50 is 22–25 µs,
so ~0.35–0.40 ms of a 7.9 ms step — 4–5%. The step is nevertheless *not* faster than single-machine: samples for
the same binary were 91.3, 110.0, 125.6 tok/s for mode 1 and 127.1 for the reference, with mode-0 at 88.8.
The honest reading is "TP=2 with this slice is at best level with the single machine (125.6 vs 127.1, one run),
worse in two of three samples, and run-to-run variance of the CPU pipeline is comparable to the effect being
measured". Same-layer QKV and the whole attention and MoE stack are still computed twice; that is the known cost
of slicing only `wo`, not a measurement error.

**7. What is still open.** (a) `libggml-hip` is not one binary across the two boxes, so "same accelerator library"
is still false; every number here is CPU-only. (b) The gather is 2x the necessary bytes — a real AllGather would
halve it; the masked AllReduce was chosen because it reuses a verified operator. (c) Mode 0's 1e-7 is *not* a bug
and should stay in the record: it is what a textbook row-parallel split costs, and it is enough to break greedy
equality on this model. (d) `--tp-poll-ms` default remains 100 ms; the first-collective warm-up is the item that
would make it safe.


## Addendum 20 — the gather is real, the warm-up moves out of the graph, and the slice's share is why TP is not faster (2026-11-30, round 24)

Addendum 19 ended with three loose ends of its own making: the gather was a masked sum that put the *full* tensor
on the wire, the first collective of a run occasionally crossed the dead-rail deadline, and "is TP=2 actually
faster" still had no arithmetic behind it. This round closes the first two and answers the third with a number
that says the question belongs to R4.

**1. Real AllGather, and what it buys.** `tools/runner/comm_op.{h,cpp}` gain
`ggml_comm_allgather_tagged()`: this rank puts its own block on the wire (`nbytes/world`), the peer's block comes
back, and the result is the rank-ordered concatenation — the same tensor the masked sum produced, for half the
bytes. `--tp-comm auto|allreduce|allgather` picks it (`auto` follows the split axis, so `--tp-split output` now
means "output channels + gather"); the hook that libllama calls was renamed `tp_collective`, and *nothing in the
fork changed*: both ends still link `libllama d9aa537649f19ccc`, so every difference below is runner-side.
Measured on one binary, same graph, same model, `-n 16`, greedy:

| quantity | `--tp-comm allreduce` (addendum 19) | `--tp-comm allgather` (this round) |
|:--|:--|:--|
| `COMM_OPS` | 256 calls / **2,621,440 B** | 256 calls / **1,310,720 B** |
| collection latency p50 | 24–25 µs | 21–25 µs |
| ids FNV64 | `48ed5e045be53d2f` | `48ed5e045be53d2f` |
| logits vs reference | byte-identical | byte-identical |
| `TP_DEBUG` rows with a gap | 0 / 256 | 0 / 256 |

The byte column is the whole point: the same 256 collectives, exactly half the traffic, and the bit-exactness of
addendum 19 survives because a gather moves bytes and re-associates nothing. The dispatch follows the axis, and
that is a measured claim rather than a reading of the code: `--tp-split input` under the same `--tp-comm auto`
prints `hooks=input-slice+allreduce` / `gather=0`, sends 2,621,440 B and reproduces addendum 19's mode-0 answer
(`81adc6af9ac83e56`, 9 of 16 tokens) — the old path still behaves like the old path.

**2. The layout trap this cost, kept in the record.** The first attempt sent `a->data + rank * nbytes/world`,
reasoning that `padded` was concatenated in rank order. It is — along `ne[0]`, which makes rank 1's block the
second half of *every row*, not the second half of the buffer. The bytes sent were therefore the wrong ones, and
the result was ids `513bf76d4d283260` (`512,273,253,6181,310` repeating) with `RANKS_AGREE=1`,
`RANK_LOGITS_BITWISE=1` and a logit dump that differs from the reference at byte 1. Two ranks agreeing bit for
bit on an answer that is wrong is precisely the trap of appendix 8, reproduced in new code and caught only because
the gate compares against the single-machine reference instead of against the other rank. The fix packs each
row's own half into a contiguous buffer, gathers that, and interleaves back: two `total/2` local copies per layer,
4 KiB in size, against a ~22 µs collective.

**3. The first collective moves out of the graph.** Addendum 19 measured the run's first collective at 17–93 ms
against a 100 ms `poll_slice_ns` deadline and lost 3 of 15 runs to it. `--tp-warmup` (default 1) now performs one
real 4 KiB collective *before the first graph*, with `poll_slice_ns` temporarily at `--tp-warmup-poll-ms`
(default 500) and restored immediately after, so the 100 ms figure keeps its meaning as a dead-rail detector
rather than becoming a warm-up cushion.

| leg | in-graph `COMM_ALL max_us` | the warm-up's own cost |
|:--|--:|--:|
| warm-up on (11 two-rank runs) | 412 / 454 / 470 / 503 / 4,535 …, all below 100 ms | rank 0 36–675 µs, rank 1 7,434–54,355 µs |
| warm-up off (7 two-rank runs) | 38,765 / 27,823 / 46,342 / 32,094 / 13,346 / 10,767 / 719–1,024 on the waiting rank | — |

The warm-up's own 7–54 ms and the in-graph 10–46 ms are the same cost — the two boxes' skew after model loading —
moved to a deadline that can absorb it. Eleven runs with it and seven without produced no abort against addendum
19's 3 of 15, which is directional and not a rate: at a 20% baseline, seven runs is expected to miss roughly half
the time. What the seven do show is that the first-call cost has not gone away — six of them still paid 10–46 ms
on the first collective — it merely no longer sits inside the dead-rail window. `COMM_FAIL tag=… bytes=…
polls_us=…` stays in place for the next occurrence. Warm-up default-on is a behaviour change; `--tp-warmup 0`
reproduces the old path.

**4. Why the step is still not faster: the slice's share (arithmetic, from the GGUF metadata).**
`e3/scripts/r24_gguf_meta.py` reads the model's own hparams (`block_count=16`, `embedding_length=2048`,
`head_count=16`, `head_count_kv=16`, `expert_count=64`, `expert_used_count=8`, `feed_forward_length=1024`,
`n_vocab=50304`) and the per-token-per-layer MAC budget follows:

| term | MAC | share |
|:--|--:|--:|
| QKV projection (2048x6144) | 12,582,912 | 18.7% |
| attention output projection `wo` (2048x2048) | 4,194,304 | **6.2%** |
| attention scores + weighted sum (2x16xctx x128, ctx=21) | 86,016 | 0.1% |
| router gate (2048x64) | 131,072 | 0.2% |
| 8 of 64 experts (3x2048x1024x8) | 50,331,648 | **74.8%** |
| total | 67,326,000 | 100% |

Attention as a block is **24.9%**; MoE is **75.0%**. Slicing `wo` can save at most 3.1% of a token, and with nine
two-rank runs the distribution no longer overlaps the reference: 101.2–119.4 tok/s (p50 step 7.99–10.80 ms) against
four single-machine runs at 126.0–129.8 (p50 7.620–7.677 ms) and a 126.2 `--tp-no-slice` control. The best TP run
is below the worst reference run, so "at best level with the single machine" is no longer the honest reading —
it is 5–21% slower. Slicing the whole attention block (column-parallel QKV, per-head attention, output-channel
`wo`) tops out at 12.5% and needs two gathers per layer instead of one. Three quarters of the work is MoE, and a
top-k weighted sum of experts is not something output-channel parallelism can keep bit-exact — that is R4's
problem, not R3's.

**4b. The cost is the tail, not the bytes — and that reorders the next step.** The gather halved the traffic and
changed nothing measurable in wall clock: allgather runs landed at 104.3–119.4 tok/s, the masked-AllReduce runs
(2x the bytes) at 101.2–114.9, an overlapping range on the same binary. The reason is in the per-call
distribution: `COMM_STAT` p50 is 21–30 µs but p99 is 250–430 µs, and that tail is paid **16 times per token**.
Summing `avg_us x calls` over the 16 layer tags (`e3/state/r24-comm-budget.txt`) puts the in-callback total at
1.3–2.2 ms/token — against 0.34–0.40 ms/token if one prices every call at p50 — which is the same order as the
1.1–2.5 ms/token the step actually lost. So the next lever is not "slice more" but "stop paying one serial round
trip per layer": overlap the collective with compute, or shrink the tail. Slicing further before that would just
add more 16x tails to the critical path. (The avg-based total also contains the first call, which carries five
prompt tokens, so it is an upper bound on the per-token tail, not a budget line.)

**5. The gate criteria are pinned.** R3's criterion was written as "ids within fp16 tolerance", which allowed a
count ("9/16 tokens") to stand in for a verdict and made a near-tie flip indistinguishable from a broken slice.
It is now: **(i)** the `--logits-out` dump byte-identical to the single-machine reference, **(ii)** every
`TP_DEBUG` row reporting `ndiff=0`, **(iii)** both negative controls behaving — `--tp-no-comm` producing answers
that differ from the reference *and from each other*, and `--tp-no-slice` reproducing the reference byte for byte.
Token-by-token counts are retired as a criterion.

**6. Still open.** (a) `libggml-hip` remains two binaries (`2bcee8809ad3b5c6` 83,676,560 B on A,
`38fad2dda36a2d9e` 83,676,304 B on B, the same 256 B machine-bound delta), so moving TP onto the accelerator
still has this prerequisite. (b) The step is not faster and will not be until the MoE side is sharded — and, per
4b, until a per-layer collective stops costing a serial round trip. (c) The warm-up is a measured fix with a
small sample, not a proven abort-rate cure: 11 warm-up runs and 7 without it produced no abort, but the first-call
cost is still there (10–46 ms in 6 of those 7 runs), it just no longer sits inside the dead-rail window.

## Addendum 21 — call-by-call pairing shows the tail is one rank waiting for the other, and that it is a variable (2026-11-30, round 25)

**1. What was added, and why the aggregate could not answer it.** Addendum 20 left one number unexplained:
`COMM_STAT` p50 21–30 µs against p99 250–430 µs. A collective is symmetric, so when one call is slow at both
ends there are two possible causes — a slow wire, or one rank arriving late at the rendezvous — and the per-end
aggregate cannot tell them apart, because it throws away which *call* was slow. The runner now writes one line
per collective (`--tp-wait-log FILE`: `step seq tag bytes us`), with `step` set before each graph and `seq`
counting calls inside it; both ranks build the same graph, so `(step, seq)` names the same node on either side.
`e3/scripts/r25_pair_waits.py` pairs the two files and reports, per pair, `min` (what the call costs when the
peer is already there) and `|a-b|` (the part one rank waited for the other). `TP_BUDGET` prints the same
arithmetic inside the run so it no longer has to be reconstructed by hand.

**2. The verdict, on 256 paired calls per leg.** Fast leg (16 threads, 122.8 tok/s): floor median **21 µs**,
skew median **3 µs** (p90 14). Slow leg (same binary, 106.5 tok/s): floor 31 µs, skew median **13 µs**
(p90 54, max 254), and of the 114 pairs above 3x floor, **113 are rank 0 waiting for rank 1** and one the other
way. Four threads: skew median 84 µs, 72 vs 17 the same direction. So the bimodality is peer *progress*, not a
slow wire — and it is a **variable**, not a constant: the same code, same bytes, same graph moved the per-call
cost 21 → 200 µs by changing how well the two ranks stay in step. What is left in the fast leg is one slow call
per graph (`seq == 0`, 9 of 20 slow pairs), which is a separate, smaller effect.

**3. Where the time is not.** `ROCE_LAT_HIST=1` in the same leg (Addendum 15's stages): `exch_pre`
(host: post_recv + post_send) is 256/257 calls at 0–2 µs, max 2.5 µs — queuing on the host is not the cost.
`exch_send` splits into a fast band (0–16 µs, 116 calls) and a 128–256 µs band (98 calls); `exch_all` shows the
same split (122 calls 16–32 µs, 104 calls 128–256 µs). The `LATSEQ` per-call series also decays *within* one
run — early steps 200–440 µs, later steps a steady ~20 µs — so "22 µs per round trip" is the warm end of a
range, not a hardware constant. Anything that prices a collective at one fixed number is wrong by up to 10x.

**4. What this does to R3's cost model.** Addendum 20's sentence becomes:

    TP per token = sum over 16 layers [ RTT + |rank0 arrival - rank1 arrival| ]

with RTT ~ 21 µs measured and the skew term measured at 3 / 13 / 84 µs depending on configuration. The `wo`
slice saves 3.1% of compute (~0.24 ms/token); what cancels it is a 0.3–1.8 ms **variable**, and its sign is
predictable from the pairing data: the rank that arrives early pays. That makes an *asymmetric* channel split
the cheapest next experiment — rank 1 doing less `wo` work is bit-exact by construction (every output channel
is still computed by exactly one rank from the full input; only `row_start`/`n_local` and the gather offsets
move), and in the slow leg rank 0 was waiting for rank 1 in 113 of 114 slow pairs.

**5. Still open.** (a) The mechanism of the ~200 µs per-graph first collective in the fast leg is not identified
(it is symmetric on both ends); it is 0.2 ms/token and would be worth removing. (b) `libggml-hip` remains two
binaries (`2bcee8809ad3b5c6` / `38fad2dda36a2d9e`) — unchanged prerequisite for accelerator-side TP. (c) All
numbers above are the CPU backend (`--ngl 0`) with the fork untouched (`libllama d9aa537649f19ccc`), and every
leg — including the 1- and 4-thread legs — reproduced the reference ids `48ed5e045be53d2f` and the reference
logits byte for byte, so the instrumentation itself changed nothing.

## Addendum 22 — the arrival side: the skew is neither compute drift nor a stable rank bias (2026-11-30, round 26)

**1. The column that was missing.** Addendum 21 measured how long each rank's call took and paired the two, which
says who waited. It cannot say *what kind* of wait it was, and the two kinds want opposite fixes: a constant
offset (the ranks enter a graph at different times) is a schedule problem, a per-layer drift (one rank's compute
between two collectives is slower) is a split problem. With `e` = the entry offset from the rank's own step
origin and `u` = in-callback time, `u_a - u_b = (S_b - S_a) + (e_b - e_a)`; the unknown start difference
`S_b - S_a` cancels in the *step-to-step change*, `(u_a-u_b)_k - (u_a-u_b)_{k-1} = cadence_b - cadence_a`,
which is the difference of the two ranks' inter-collective compute and needs no clock alignment between the
machines. So the wait log's line becomes `step seq tag bytes us entry_us`, the origin being stamped in
`ggml_comm_set_step()` (before the graph is built), and `e3/scripts/r26_pair_arrivals.py` reports it per node.
`ggml_comm_step_budget()` + `TP_STEPBUDGET` give the same arithmetic per graph (one sample per graph, prompt
kept apart), which closes the measurement-basis gap left by Addendum 21: the run-level average had the prompt
graph inside it.

**2. Two legs, 240 cadence pairs each, say the ranks compute the same.** `CADENCE_DIFF` median **0 µs** (leg 1)
and **1 µs** (leg 2), p10/p90 −8/+10 and −7/+9, per-layer values 415–468 and 418–561 µs. Identical code on
identical hardware should look like this; what matters is that it rules out "one rank is slower per layer" as
the source of the 3–84 µs skew from Addendum 21. The skew also does not grow with the node index
(`SKEW_SLOPE` median 0.17 / −0.01 µs per node), which is the other half of the same statement.

**3. The direction is not stable, so there is no bias to compensate.** Share of pairs in which rank 0 waited:
**16%** (leg 1), **59%** (leg 2), **77%** (the spin leg) — and the slow pairs' split `a_late:b_late` goes
14:13 → 12:92 → 84:7. Same binary, same command line, minutes apart. Addendum 21's "113 of 114 slow pairs are
rank 0 waiting for rank 1" therefore does not generalize: it was one leg's sample, not a property of the
deployment. **Addendum 21 §4's next step — an asymmetric 45/55 channel split — is withdrawn**: it would
compensate a systematic per-rank difference that the cadence column shows is ≤1 µs/layer, and its maximum
leverage is anyway ~1.7 µs/layer (one of 16 heads of a `wo` that is 6.2% of a layer's multiplies), against
skew medians of 4–8 µs and p90 of 19–71 µs.

**4. The first collective of every graph costs 4–7× the steady floor, symmetrically.** By node index (paired
`min(u_a,u_b)` / `max`): seq 0 = **150/216 µs** and **84/117 µs** in the two default legs, seq 1–15 = 20–21/22–30 µs.
Both ends' `ENTRY0` (graph origin → layer 0's collective) are within 6 µs of each other (174/168, 174/171), so
this is not one rank waiting: it is the cost of re-entering the transport path after a graph was rebuilt, once
per token (0.08–0.15 ms/token). `ROCE_SPIN_US=20000` dropped seq 0 to 80 µs but the leg got slower overall
(100.3 vs 118.6 and 110.7 tok/s) *and* 84 µs was already observed without it, so the honest reading is
"spin does not separate from the leg-to-leg spread" — round 19's negative result for `ROCE_SPIN_US` stands.

**5. R3's cost is now fully accounted for.** Leg 1: reference p50 7.582 ms (131.5 tok/s) against TP p50 8.020 ms
(118.6 tok/s) = **+438 µs/token**; the median decode graph's collective total is **479 µs** (rank 0) / 583 µs
(rank 1), and `1 x seq0 + 15 x floor` from the same leg is 150 + 15x21 = **465 µs**. There is no residual
mystery line item. What remains is 16 round trips per token, one of which pays a re-entry penalty — so the only
two levers left are *fewer round trips per token* (R4/EP, or a coarser split) and *a lower floor* (transport),
not the bytes (Addendum 20) and not the ratio (this addendum).

**6. Correctness unchanged.** Four legs of the new binary (`runner 0e041047eb50ad17`, byte-identical on both
hosts) reproduce ids `48ed5e045be53d2f`, `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `REF_VS_CLI_BITWISE=1`, and
`--tp-no-comm` still returns all-`616` on rank 0 (`0488b09024c2de03`) against `d0b79eb00cfab0b2` on rank 1 with
`RANKS_AGREE=0`. The negative control also shows `TP_STEPBUDGET decode_graphs=0` when no collective runs, i.e.
the per-graph table is driven by calls, not by the step counter. Fork untouched (`libllama d9aa537649f19ccc`);
`libggml-hip` is still two binaries (`2bcee8809ad3b5c6` 83,676,560 B vs `38fad2dda36a2d9e` 83,676,304 B).

## Addendum 23 — the floor is the wire, and the receive side was the cliff (2026-11-30, round 27)

**1. Addendum 22 closed the cost model but left a fork in the next step.** Two mutually exclusive moves remained:
make a round trip cheaper (transport) or make fewer of them (graph structure). Choosing between them required
knowing how much of the 21 µs is the wire and how much is waiting for a peer that has not arrived. The wait log
cannot answer that: it only sees its own entry and exit.

**2. `--tp-probe`: the graph node's own function, without the graph.** `runner --tp-probe N` calls
`roce::allgather()` — the exact function `allgather_cb()` calls — N times back to back, before the model is
loaded, with no graph and no thread pool. `ExchPhases` splits every exchange into post / first completion /
second completion / copy-out **and records whether the first completion was the SEND or the RECV**, because those
two mean opposite things (the peer's NIC ACKed late vs the peer's send arrived late). `--tp-probe-delays` makes
rank 1 busy-wait L µs before each call, turning peer skew into an input axis instead of something inferred.

**3. The floor is real, and it is not the host.** delay 0, 200 exchanges, both ranks: total p50 **18 µs**
(p99 1296, max 2221), with `post 0`, `first completion 16`, `second 1`, `copy 0`; the first completion was the
RECV in 177 of 200. So the exchange is symmetric, the host posts in well under a microsecond, and 16 µs is the
data arriving — the number is not an artefact of the graph or of the callback. Addendum 22's 21 µs is 16 µs of
wire plus ~5 µs of graph-side arrival difference.

**4. A peer that is 5–10 µs late turned 18 µs into 2.1 ms — and that is the old double peak.** delay 5:
total p50 21 / p99 **2112**; delay 10: p50 **2093**. Mechanism: the receiver has not posted a RECV yet, the SEND
is answered with an RNR NAK, the retry pushes the completion past `ROCE_SPIN_US` (200 µs), and `poll_one` falls
into `sleep_us(50)`, which on these boxes costs ~2 ms of timer slack (measured in round 17). Addendum 15's
"slow peak is a quantised step" and round 17's bimodal 34 µs / 2.2 ms are the same cliff seen from the caller.

**5. New code: a preposted receive ring (`ROCE_RX_DEPTH`, default 1 = old behaviour).** After `handshake()` (and
`recover()`), each live rail posts `depth` RECVs at `buf_len/2 + slot*slot_bytes`; `exchange2` consumes one slot,
copies it to the caller's `off_recv`, and re-posts that slot before returning, so `depth` RECVs stay outstanding
across the peer's gaps. Two guards: the payload must fit a slot, otherwise the call **throws** instead of
silently mixing the two receive schemes (a leftover RECV ahead of a fresh one in the CQ would put the payload in
a slot nobody reads), and the completion's `wr_id` must equal the expected slot, so a diverged exchange sequence
fails at the point of divergence. Depth 1 is the default because `comm_pair`/`bench` carry 512 KiB payloads,
where a 1 MiB staging buffer only leaves 256 KiB slots; the sizing rule has to be settled before the ring can be
the default.

**6. The ring removes the cliff.** Same probe, `ROCE_RX_DEPTH=2`: delay 0 → 16 µs (p99 35, min 3); delay 5 →
20 µs (p99 **22**); delay 10 → **26 µs** (p99 31, max 67). The cost becomes linear in the peer's lateness instead
of quantised to 2 ms, and the symmetric minimum drops from 17 to 3 µs.

**7. On the real graph it buys the tail, not the median.** Three independent legs per arm, olMoE `q4_k_m`,
`--ngl 0`, `-n 16`, 16 threads, `ROCE_MIN_RNR=1`: the collective time summed across both ranks over 16 graphs
goes **43,158 / 86,149 / 26,653 µs → 18,543 / 19,211 / 19,349 µs** (2.2–4.5×, and all three ring legs are below
the best non-ring leg), the per-node maximum over paired nodes goes **3136 → 427 µs**, and the 2 ms-class
outliers disappear. But p50/token is 8.075 ms (mean of three) without the ring against 8.374 ms with it, and
tok/s 112.6 against 115.8 — the two directions disagree, so nothing is claimed for wall clock. The reason is in
the pairing: per-node cost (max of the two ranks) averages **139 µs without / 135 µs with** the ring, against a
16 µs floor. **The 8× difference is the two processes reaching the same node at different times** — graph node
plus thread pool plus logging — not the transport.

**8. Consequence: R3's speed line is closed as a negative.** At batch 1 any layer-wise split costs one round trip
per layer; 16 × 16 µs = 256 µs is the arithmetic floor of this form, and the measured body of the cost is the
per-node arrival difference, which flips between legs (56%/40% and 1%/99% of nodes in the two wait legs) and
therefore cannot be compensated by an asymmetric split (Addendum 22 §3). The next move is fewer synchronisations,
i.e. R4's local-first expert routing, where a layer whose chosen experts are all local needs no exchange at all.

**9. Correctness unchanged.** Six TP legs (three per arm) reproduce ids `48ed5e045be53d2f` with
`RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `REF_VS_CLI_BITWISE=1`, `COMM_OPS 256 calls / 1,310,720 B`; the
negative control with the ring on (`--tp-no-comm`) still returns all-`616` on rank 0 (`0488b09024c2de03`) against
`d0b79eb00cfab0b2`, `RANKS_AGREE=0`, `COMM_OPS calls=0`. The ring changes where bytes land, not which bytes or
in what order they are summed, so bit-exactness was the expected outcome — this is its regression, not new
evidence for it. Fork untouched (`libllama d9aa537649f19ccc`); `libggml-hip` is still two binaries
(`2bcee8809ad3b5c6` 83,676,560 B vs `38fad2dda36a2d9e` 83,676,304 B).

## Addendum 24 — one graph-side collective costs ~40 µs on the median, and the wait is not hidden (2026-11-30, round 28)

**1. The fork in the road needed a price that nobody had measured.** Addendum 23 closed R3's speed line as a
negative and pointed at "16 synchronisations per token" — but from round 24 on the *count* was a constant (16
layers, one collective each), so the cost of **one** graph-side collective had never been measured. Without it,
"fewer round trips" and "a cheaper round trip" cannot be ranked, and R4 has no budget to design against.

**2. `--tp-stride K`: the count becomes an input axis.** `apply_tp.py` v3 adds `stride` to
`llama_tp_configure()` and `build_attn_out_tp()` decides *before* splitting: a layer with
`il % stride != 0` (or any layer when `stride < 1`) runs the plain `build_lora_mm()` on both ranks — the
single-machine projection bit for bit — and the graph contains no collective node for it. `stride 1` is rounds
23–27, `stride 0` is "transport up, nothing on the wire". A second export, `llama_tp_stats()`, reports the
build-time counters `sliced` / `skipped`, so "this layer did not communicate" is a printed number instead of an
inference from call totals; `runner --tp-stride` drives it and prints `TP_GRAPHSTAT`.

**3. Wiring the counters exposed how the runtime reuses graphs.** The first print showed
`sliced=32 skipped=0 calls=256` at `stride 1`. That is not a counting bug: the context **builds one graph per
shape** (prompt, then decode) and re-executes it, so 16 layers x 2 shapes = 32 build-time decisions while
16 nodes x 16 executions = 256 wire calls. `stride 2` gives `sliced=16 skipped=16 calls=128`, which pins the
reading. The first version of the line tried to derive "the one warm-up call" from `calls - sliced` and printed
`warm_calls=224`; it was wrong, was removed before any timing leg ran, and the line now prints only `calls` and
`bytes`.

**4. Both ends rebuilt; the build bases are still aligned.** The fork is repatched on both boxes by
`revert` (from the applier's own backup of the pre-patch trio) followed by `apply` v3 — no textual surgery on the
previous version. `libllama` becomes `d11fa4318d43a79e` and is **identical on both ends**; `runner` is
`196563b9c3c5a0e2` (163,104 B), also identical. `libggml-hip` was not rebuilt and is still two binaries
(`2bcee8809ad3b5c6` 83,676,560 B vs `38fad2dda36a2d9e` 83,676,304 B).

**5. Correctness is not the variable.** Forty legs plus the controls all reproduce ids `48ed5e045be53d2f` with
`RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `REF_VS_CLI_BITWISE=1`. `stride 0` is the strongest control this line
has had: transport up, hook installed, **zero collectives in the graph**, and logits byte-identical to the
`world=1` reference — which is also the proof that a skipped layer is a complete projection and not a silently
partial one. The negative control (`--tp-no-comm`, stride 1) still has to be wrong and is: rank 0 all `616`
(`0488b09024c2de03`) against rank 1 `d0b79eb00cfab0b2`, `RANKS_AGREE=0`, `COMM_OPS calls=0`.

**6. The ladder, 10 legs per arm** (olMoE `q4_k_m`, `--ngl 0`, `-n 16` greedy, 16 threads, `ROCE_MIN_RNR=1`,
`ROCE_RX_DEPTH=2`), per-leg p50 in ms/token:

| arm | n | p50 median | min | p25 | p75 | p99 median | tok/s median | collectives/run |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| reference (world=1) | 5 | **7.671** | 7.653 | 7.670 | 7.687 | 8.304 | 129.25 | 0 |
| stride 0 | 10 | **7.671** | 7.584 | 7.638 | 8.361 | 9.047 | 125.11 | 0 |
| stride 1 | 10 | **8.321** | 7.783 | 7.852 | 8.807 | 10.064 | 120.15 | 256 |
| stride 2 | 10 | 8.229 | 7.699 | 7.750 | 8.551 | 9.214 | 122.33 | 128 |
| stride 4 | 10 | 7.721 | 7.692 | 7.709 | 8.573 | 8.909 | 123.88 | 64 |

Three readings. (a) `stride 0` is indistinguishable from the single machine (same median, lower quartile even
faster), so the slice-plus-mask graph construction costs nothing and **R3's entire wall-clock cost is the
collectives**. (b) `stride 1 - stride 0` is **+0.649 ms/token over 16 collectives = 40.6 µs each** at the median;
quartile to quartile it is only +0.214 ms (7.638 -> 7.852, i.e. 13 µs each), so the honest bracket is **13–41 µs
per collective**. (c) `stride 2` (+0.557 ms) and `stride 4` (+0.050 ms) do not order themselves against each
other — the quartile spreads are ±0.8 ms — so the count axis is only resolvable at its ends.

**7. The price matches the paired wait, i.e. it is not hidden by compute.** Pairing both ranks' wait logs
(`r27_pair.py`, unchanged; node cost = max of the two ranks) over three to four legs per stride gives per-graph
decode sums with medians of ~650 / ~290 / ~192 µs per token for stride 1 / 2 / 4, and per-node maxima of
22–105 µs. The stride-1 total is the same order as the +0.649 ms the ladder attributes to the collectives:
nearly all of the waiting lands on the median, which is what round 27 could only infer.

**8. Self-falsification: "the waiting time is conserved" was one leg, and it did not reproduce.** The first
stride-2 wait leg measured 90 µs per node and a per-graph sum of 728 µs — half the nodes, the same total —
which reads as "the wait is set by how far the ranks have drifted since the last rendezvous, so removing
collectives buys nothing". Two repeats gave 22 µs / 178 µs and 25 µs / 187 µs. The conserved-wait reading is
withdrawn: the total falls roughly with the count, and stride 2 versus 4 is not separable at this spread.

**9. Consequence for R4.** A split that adds one collective per MoE layer pays ~40 µs per layer and has to buy
more compute than that. One layer costs ~480 µs of the 7,671 µs token (arithmetic: p50 / 16 layers) and the MoE
FFN is the dominant MAC, so halving it across two ranks is worth an order of magnitude more than the extra
sync — R4's one-collective-per-layer design has margin, unlike R3's, whose `wo`-only slice saves 6.2% of layer
MAC and could never repay 16 x 40 µs. The ceiling of "remove synchronisations" is also measured now: taking the
count from 16 to 0 is worth at most 0.65 ms (~8%), against ~3% of compute saved, so the next move is *making the
extra synchronisation buy compute*, not removing synchronisations.

**10. Scope.** Every number above is a CPU-backend measurement (`--ngl 0`); `libggml-hip` still differs between
the two boxes. Per-leg p99 is the 15th of 15 decode samples (the sample count travels with every figure), so
p99 columns are "the worst step of that leg", not a percentile of thousands.

## Addendum 25 — R4's first step: splitting the expert FFN's intermediate dimension is the first split that pays (2026-11-30, round 29)

**1. Addendum 24 priced the sync; this addendum spends it on compute.** R3 split the attention output
projection, which is 6.2% of a layer's MAC, and paid one collective per layer for it — a trade that cannot
close. The MoE block is 75.0% of the same layer (round 24 arithmetic), so the same collective now buys about
half of the expert arithmetic per rank. `apply_tp.py` v4 cuts the expert FFN's **intermediate** dimension:
`up_exps`/`gate_exps` are `[n_embd, n_ff, n_expert]` and are cut on their second axis, `down_exps` is
`[n_ff, n_embd, n_expert]` and is cut on its first, so each rank computes `n_ff/world` columns of *every*
selected expert, and **one AllReduce(SUM) per MoE layer**, issued after the router weights and the per-token
slot sum, completes the answer on an `[n_embd, n_tokens]` tensor. For olMoE the local half is 512 of 1024
channels, which is a whole number of q4_K blocks, so the row offset is `ggml_row_size(type, lo)` and not
`lo * element_size` — the same trap the attention split documents for `wo`.

**2. It is deliberately not bit-exact, and the gate says so.** The down projection now accumulates over half
of the intermediate channels per rank and the two partial sums are added afterwards, so the summation order
differs from the single machine. The criterion is therefore the **id vector** plus a relative gap — round 29
measured `rel = 2.440e-02` on the exported logits (`max_abs 0.5138` against `scale 21.06`, `ndiff 804862` of
`804864`), a value that is **identical to the last digit across fourteen legs** because the split is
deterministic. Demanding byte equality here would be a false gate; accepting "both ranks agree" would be the
appendix-8 trap, so the negative control carries that job.

**3. How to read 2.44e-02 without lying about it.** The same binary's attention split stays byte-identical to
the reference (`REF_VS_CLI_BITWISE=1`, `rel=0.000e+00`, four legs), so the divergence is caused by the expert
split and not by the harness. Its magnitude has a precedent: round 23 measured 4.8e-07 **in-layer** for the
re-associated attention split and still 1.9e-02 end-to-end, because router gain drifts amplify small
differences (1e-06 at layer 1 to 6e-03 at layer 15). The ids survive here for a measurable reason, not by
luck: the top-1 logit moves by at most 0.09 across the sixteen steps and every margin stays positive, the
tightest step included (0.0654 reference vs 0.0579 split). **Gap, stated openly:** `TP_DEBUG`'s probe only
covers `build_attn_out_tp`, so this round has **no in-layer number for the MoE path**; that is the first item
of the next round rather than a number this addendum pretends to have.

**4. The result: the first split that beats the single machine.** olMoE `q4_k_m`, `--ngl 0`, `-n 16` greedy,
16 threads, `ROCE_MIN_RNR=1`; per-leg p50 in ms/token, medians across legs:

| arm | legs | p50 median | p99 median | tok/s median | collectives/run |
|:--|--:|--:|--:|--:|--:|
| reference (world=1) | 8 | **7.841** | 8.533 | 126.47 | 0 |
| R4 split, `ROCE_RX_DEPTH=2` | 8 | **6.772** | 7.701 | **142.95** | 256 |
| R4 split, `ROCE_RX_DEPTH=1` (default) | 4 | 8.374 | 9.923 | 117.90 | 256 |
| R4 split, `--tp-no-comm` (compute only) | 4 | **6.374** | 7.071 | 154.09 | 0 |
| R3 attention split, depth 2 | 4 | 8.258 | 9.853 | 119.21 | 256 |

Three subtractions make the round's arithmetic (all from the table): `7.841 - 6.374 = 1.467 ms/token` is what
halving the FFN buys (18.7%), and that arm has **no collective in the graph at all**, so the saving is not
transport; `6.772 - 6.374 = 0.398 ms / 16 = 24.9 µs` per collective is what it costs, matching the paired wait;
the net is **-1.069 ms/token (-13.6%) and +13.0% tok/s**. R3 on the same binary is still `+0.417 ms` and saves
an upper bound of ~0.5 ms, so its direction is unchanged — the recessive split was the axis, not the two
machines.

**5. The receive ring is not an optimisation here, it is the difference between winning and losing.** Same
slice, same binary, same model, only `ROCE_RX_DEPTH`: **8.374 -> 6.772 ms/token**. The per-call wait log says
why. At the default depth every MoE collective costs **161 µs (rank 0) / 207 µs (rank 1)**, uniformly over all
sixteen layers (134–247 µs, so it is not one outlier), against a 15 µs floor, and the direction is one-sided:
**238 of 240 pairs have rank 1 slower** by 30–68 µs. With the pre-posted ring the same calls cost **20 / 22 µs**
against a 5 µs floor, and the direction dissolves (106:129, median difference -2 µs). Round 26 measured the
opposite on the `wo` collective — direction flipping between legs, no stable bias — and the difference between
the two placements is exactly the compute in front of the collective: the MoE FFN is ~3x the attention block,
so a small arrival difference is amplified into "the receiver has not posted yet", which then eats the
RNR-plus-poll-sleep quantum. This is the receive side again, not the wire, and it confirms addendum 23 from a
second placement.

**6. A broken instrument, fixed while it was in the way.** `TP_STEPBUDGET` printed
`decode_graphs=0 / prompt_graph_us=-1` from round 27 through round 28 for every leg. The cause is not the
budget arithmetic: `ggml_comm_set_step()` decided "did this step call anything?" from `comm->seq`, and `seq`
only advances inside the `--tp-wait-log` branch of `account()`. Runs without a wait log therefore closed no
step at all, while `TP_BUDGET calls=256` on the same line was correct. Round 29 adds `step_calls`, incremented
unconditionally, and the per-graph budget is back (`decode_graphs=15` on every R4 leg, `0` on the compute-only
arm where zero calls really did happen). A counter that only moves when a debug file is open is not a counter.

**7. One transport failure, recorded without a story.** The first R3 leg of the round died at the warm-up:
`COMM_WARM kind=allgather bytes=4096 us=675183 rc=1`, `wait_one failed on rail enp101s0d1 (idx 1): local
length error`, then `COMM_FAIL tag=blk.0.attn_tp ... Work Request Flushed Error` on one end and `remote invalid
request error` on the other, `CLI_RC=134`. The identical command passed a minute later with logits
byte-identical to the reference. It is filed as "1 of 4 R3 legs failed at the start" — the same class round 23
recorded (3 of 15) — with no attribution, because one occurrence cannot separate a stale QP from a scheduling
artefact. The leg after it also ran 40% slow (11.599 ms/token), which is the other half of the lesson: legs in
one round are not homogeneous, and medians only save you when there are enough of them.

**8. Scope.** Everything above is a CPU-backend measurement (`--ngl 0`). `libllama` is now
`8d45a7a076a23b60` on **both** ends and `runner` is `1ec93cfc5c09065e` (163,144 B) byte-identical on both,
but **`libggml-hip` is still two binaries** (`2bcee8809ad3b5c6` 83,676,560 B vs `38fad2dda36a2d9e`
83,676,304 B) — unchanged from rounds 22–28, so no accelerator-side claim is made. Per-leg p99 is the worst of
fifteen decode samples, not a percentile of thousands.

## Addendum 26 — the expert split's error is created by the router, not by the split (2026-11-30, round 30)

**1. Addendum 25 left one number missing, on purpose.** It reported the expert-FFN split's
end-to-end effect (
el = 2.440e-02 on the logits, deterministic) and stated that the in-layer
error had not been measured, because `TP_DEBUG`'s probe only covered `build_attn_out_tp`. Without that
number two very different stories fit the same data: a split that computes `rel 1e-2` per layer
(wrong, and the ids would be surviving by luck) or a split whose per-layer error is `~1e-7` and
whose end-to-end effect comes from the router amplifying last-bit differences across sixteen
layers.

**2. `apply_tp.py` v5 measures it, in the same graph.** With `TP_DEBUG=1` `build_moe_ffn()`
records the tensor the expert GEMMs consume, runs the layer a second time with the *full* expert
matrices (`tp_moe = false` flips what the existing `build_experts` lambda reads — no second copy
of the GEMM code), applies the same router weights and the same slot sum, and compares the two
outputs at execution time: `TP_MOE_DIFF blk=N n=… ndiff=… max_abs=… scale=… rel=…`. The probe op
is the one the attention split has used since v2, so it grew a `kind` label instead of a twin
implementation, and both axes now print through one code path. Cost is one extra FFN per layer on
debug legs only (measured: 10.83 ms/token on the `-n 8` debug leg against ~7.5 ms/token without).

**3. The number: 1.3e-08 … 2.24e-07 relative, flat across depth.** 128 lines per rank (8 graphs ×
16 layers), all 128 identical between the two ranks. Layer 2 has the largest absolute difference
(`7.63e-06`) on the largest scale (`41.6`); layer 5 has `1.49e-08` on `0.086`; the *ratio*
is what stays constant (median ~1.1e-07, max 2.24e-07) from layer 0 through layer 15. A split that
were numerically broken would trend with depth; this does not. `ndiff` is about 88% of elements —
almost every float moves in its last bits — which is exactly what re-associating the down
projection's accumulation should do.

**4. So the 2.44e-02 is amplification, and the arithmetic says how much.** `2.440e-02 /
2.24e-07 = 1.1e5`, i.e. ~2.1× per layer over sixteen layers. That is the same order addendum 19
measured for router gain drift on the *attention* axis (`1e-06` at layer 1 → `6e-03` at layer
15), and it is consistent with addendum 25's observation that the top-1 logit only moves by ≤0.09
and every margin stays positive. The honest sentence is therefore: **the split is numerically clean
inside a layer; the router turns its last-bit differences into a 2.4e-02 logit shift over the depth
of a token, and the ids survive because the margins are wider than the shift.** The gate stays
"ids equal + relative gap", not byte equality — v5 does not make the split exact, it makes its error
attributable.

**5. The instrument gets a control on the same binary.** `TP_DEBUG=1` with the attention axis
(`--tp-split output --tp-stride 1 --tp-moe 0`) prints 64 `TP_DIFF` lines per rank, **every one
`ndiff=0 max_abs=0 rel=0`**, ids `11b10ddf44d9b8af` on both ranks. The same op that reports
1e-7 on the expert path reports exactly 0 on the attention path, so the 1e-7 is a property of the
split, not of the instrument.

**6. Correctness and timing on the v5 binary, with the caveats doing their job.** Seven `moe`
legs produced `48ed5e045be53d2f` (the single-machine id vector, also produced by all three
reference legs), `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `rel=2.440e-02` identical to the
last digit and `TP_MOESTAT moe_sliced=32 moe_skipped=0`. The negative control (`--tp-no-comm`)
still disagrees between the ranks (`7628d6229d89f73f` vs `cab95a059f730597`, `rel=8.514e-01`,
`calls=0`), so the positive legs are not the appendix-8 trap. Timing, medians over this round's
legs: reference 8.026, depth-1 7.531, depth-2 **7.266** (p99 7.824, 137.90 tok/s), compute-only
6.353 ms/token. The ordering of addendum 25 reproduces (depth 2 < depth 1 < single machine) but the
margin does not, and the legs say why: the three reference legs alone span 7.645–8.621 and one
depth-2 leg carried a 10.1 ms collective. **No new speed claim is made here**; addendum 25's
8-leg-per-arm 1.07 ms stands as the estimate, and this round's legs exist so the rebuilt binary has
its own numbers.

**7. Still open, unchanged.** The receive ring's default is still 1: `staging 1 MiB / (depth+1) =
256 KiB` per slot, so a 512 KiB exchange throws in `exchange2()`. The fix (slot = max(payload, …),
buffer grown to `depth × slot` instead of the slot derived from the buffer) is a `RailSet::open()`
signature change plus a `bench 512 KiB` leg and was not done this round. Expert **sharding** is
untouched again: every rank still holds all weights, so resident memory did not move.

**8. Build.** Both ends: `revert` → `apply` v5 (**+472/−13** lines) → `cmake --build -j32` →
`make runner`; `LLAMA_ERRORS=0`, `LLAMA_WARN=0`. `libllama` `2ec7cbc302d9a8e0`,
`libggml-cpu` `4e3c2ed73fdb2859`, `src/llama-graph.cpp` `301f26db4fbb966b` and `runner`
`1ec93cfc5c09065e` (163,144 B) are identical on both ends; `runner` is unchanged from round 29
because the new code lives in the fork. `libggml-hip` is **still two binaries**
(`2bcee8809ad3b5c6` 83,676,560 B vs `38fad2dda36a2d9e` 83,676,304 B) and every number in this
addendum is a CPU-backend measurement (`--ngl 0`).

## Addendum 27 — the preposted receive ring becomes the default, because the slot is now sized by the payload (2026-11-30, round 31)

**1. The blocker addendum 25 named was one line of arithmetic, and it was the wrong line.**
Round 27 added `ROCE_RX_DEPTH` (prepost rings N RECVs per rail, refill one per consume) and
round 29 measured that the R4 expert split is 8.374 ms/token at depth 1 and 6.772 at depth 2 —
i.e. the only positive result this line has ever produced was gated behind a non-default knob.
The default stayed 1 because the slot was *derived from the buffer*:
`rx_slot = (buf_len/2)/depth`, so on the runner's 1 MiB staging buffer depth 2 meant 256 KiB
slots and any exchange bigger than that threw. The payload is what the caller knows; the buffer
is what we choose. `RailSet::open(netdevs, blen, max_msg = 0)` now sizes the slot from
`max_msg` (`align4096(max_msg)`) and grows the buffer to `2 * max(blen/2, depth * slot)`, so
`depth` no longer bounds the message. `max_msg = 0` keeps the old rule for callers whose largest
message is not a constant (the TP graph moves `tokens × hidden × elem`, and the prompt graph's
token count is not known at `open()` time).

**2. The collectives had to learn the same fact.** `allreduce`/`allgather`/`alltoallv` chunked
by `buf_len/2`. After the growth rule that can exceed a slot, so a 512 KiB allreduce on a 1 MiB
buffer would have thrown *after* the fix — a regression hiding behind the bug it fixed. They now
chunk by `RailSet::msg_cap()` (min of the staging half and the armed slot), and `test.cpp`'s bulk
stream does the same. The guard in `exchange2()` is unchanged: a payload bigger than a slot is
refused, never overrun.

**3. Measured: the exact case that used to throw.** `comm_pair --mode bench --bench-kib 512`
with `--staging-mib 1` (524,288 B per direction, 50 allreduces): at the default depth 2 the
buffer grows 1 MiB → 2 MiB, `slot_bytes=524288`, `OP_AVG_MS 0.215`, p99 1,918/319 µs, rc=0. The
control at `ROCE_RX_DEPTH=1` keeps the 1 MiB buffer and the classic path (`0.259 ms`, p99
2,480/2,476); `ROCE_RX_DEPTH=4` works with a 4 MiB buffer. The cost of the fix is MR footprint:
4 MiB instead of 2 MiB per rank on that leg — still inside 395-A's 8 MiB non-root cumulative
`RLIMIT_MEMLOCK` (addendum 9).

**4. Making it the default changed no delivered byte on the R2 gate.** Four staged shapes,
`graph`, and `alltoallv` re-run once with no environment variable: digests
`c851900768bcad79` / `77fb377c9e8705e2` / `ff600f28960f4e6a` / `c47bda5e783771ba`,
`graph 1fcce799edeede7a`, `MAX_REL_ERR 1.09441352e-07 … 2.35320418e-07`, cross-rank digests
equal, `A2AV_VERIFY PASS` — all identical to rounds 16–24, and `buf_bytes` stayed 8,388,608
(no growth, because `comm_pair`'s largest payload — 1 MiB — fits a slot there).

**5. End to end with no environment variable.** `moe` legs on the rebuilt `runner
c463db63d819d526`: ids `48ed5e045be53d2f` (the single-machine vector), `RANKS_AGREE=1`,
`RANK_LOGITS_BITWISE=1`, `rel=2.440e-02` (same value as addenda 25/26),
`TP_MOESTAT moe_sliced=32 moe_skipped=0`. Negative control unchanged: ranks disagree
(`7628d6229d89f73f` vs `cab95a059f730597`, `rel=8.514e-01`, `calls=0`).

**6. Timing, same session, 3 legs per arm (median p50 ms/token).** Reference 7.673
(7.648–8.508, p99 7.956, 129.93 tok/s), default ring **7.283** (7.280–7.327, p99 7.737,
137.21 tok/s), `ROCE_RX_DEPTH=1` 9.722 (9.003–9.842, p99 12.008, 111.66 tok/s), plus one
explicit depth-2 leg at 6.770 with a 15.8 ms p99 outlier. The default therefore reproduces the
depth-2 arm without being told to, and beats the single machine by 0.390 ms/token (−5.1%) /
+5.6% tok/s. **That is not a replacement for addendum 25's 8-legs-per-arm 1.07 ms**: three legs
per arm, a reference spanning 0.86 ms, and an outlier in the sanity leg are exactly the sampling
addendum 26 refused to build a claim on. What this round earns is the default flip and its
byte-neutrality, not a speed record.

**7. Still open.** Expert **sharding** (every rank still holds all weights; resident memory did
not move), the `-n 64` hardening of the ids criterion, and an ≥8-legs-per-arm re-estimate. `bench`
still passes `max_msg = 0`: a `--chunk-mib` beyond half the staging buffer is refused with the
message pointing at `ROCE_RX_DEPTH=1` rather than silently allocating a bigger MR.

**8. Build.** `make -C tools/roce roce-test roce-bench` + `make -C tools/runner runner comm_pair`
against `~/src/tp-clean`; no warning or error on either end. The fork patch is untouched this
round, so `libllama 2ec7cbc302d9a8e0`, `libggml 10188c27bc6b9095`, `libggml-base
9cfc68451dc347b1`, `libggml-cpu 4e3c2ed73fdb2859`, `libggml-rpc 125eb046f7645848` and all four
new binaries (`runner`, `comm_pair`, `roce-test`, `roce-bench`) are byte-identical on both ends.
`libggml-hip` is **still two binaries** (`2bcee8809ad3b5c6` 83,676,560 B vs `38fad2dda36a2d9e`
83,676,304 B, the same 256 B delta as rounds 22–30), and every number above is a CPU-backend
measurement (`--ngl 0`).

## Addendum 28 — libggml-hip is two binaries because of libstdc++, not because of two implementations (2026-11-30, round 32)

**1. The question this closes.** Every round from 21 to 31 shipped its numbers with the same caveat: the
CPU-side libraries are byte-identical on both boxes, `libggml-hip` is not. Until round 31 that was harmless,
because every TP leg was measured with `--ngl 0`. The moment a result is asked for on the GPU backend, the
caveat becomes the answer's weakest link: is one of the two boxes running a different ggml, or the same ggml
built twice?

**2. Removing the variables that were still in play.** Round 22 already built both ends from `git archive HEAD`
at the same absolute path with the same flags, so "different checkout" was out. What was not fixed: each end
archived its own tree, the build was never audited at object level, and "same flags" was a memory. Round 32
fixes all three. One tarball, made on A (`git archive --format=tar HEAD`, sha256
`ea71b3452bd579ee0d8e99f58683637d380af183aed9c1010723757c00aa4e8f`, 38,864,570 B, HEAD `79c69f4b…`), shipped
to B by `scp`, and **verified on the far end before extraction** — so the inputs are byte-identical, not
merely the same commit. Both extracted to `~/src/tp-r32`, both configured by the same `cmake` line
with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, both built with `LC_ALL=C TZ=UTC` and `-j32`: 121 s and 122 s,
0 errors, 13 warnings each.

**3. Still two files.** `libllama 5729afdb…`, `libggml 5ec78dac…`, `libggml-base 0b071956…`,
`libggml-cpu bcabc6d9…` are identical on both ends. `libggml-hip` is **`85b76cd2…` 83,676,544 B on A and
`14f26248…` 83,676,296 B on B** — a 248-byte delta, same family as the 256/408 B of rounds 22–31.

**4. Object level: 148 of 150 are byte-identical.** The two that differ are `ggml-cuda/ggml-cuda.cu.o`
(355,816 vs 355,416 B) and `ggml-cuda/mmq.cu.o` (same size, different bytes). Both were compiled with a
**byte-identical command line** — the per-file command hashes in the two `compile_commands.json` files agree
(`7180ae216a18c768` and `79688856953c9a15`). So neither the source, nor the compiler invocation, nor the
build directory explains them.

**5. ELF forensics: the GPU code is identical, the host glue is not.** In `ggml-cuda.cu.o`, `.rodata` is
identical (1,872 B), `.hip_fatbin` is identical (11,160 B; the library-level `.hip_fatbin` is 65,172,576 B on
both, also identical), and `.text` differs (102,482 vs 102,322 B). Only three symbols change size:
`ggml_cuda_init` (3342→3178), `ggml_cuda_device_description` (2475→2473, and after normalising addresses its
637 instructions are *the same*), and one `std::rotate<ggml_tensor**>` instantiation (1303→1347). The
5,270 differing runs in `.text` are dominated by shifted relative jumps: two functions changed length, so
everything after them moved. In `mmq.cu.o` the whole difference is **4 runs / 30 bytes, all inside
`ggml_cuda_mmq_get_prec_env()`** — the function that does `getenv("GGML_CUDA_MMQ_PREC")` +
`std::string` + `std::tolower()`.

**6. The cause.** Same clang binary on both ends (`72967e6bb7977da4`, clang 24.0.0), same command line, but
**different C++ standard library headers**: A resolves `/usr/lib/gcc/x86_64-linux-gnu/15/.../include/c++/15`,
B resolves `.../16/.../include/c++/16`, because B has `gcc-16` installed and clang picks the newest. That is
exactly why the two differing translation units are the two whose code inlines `std::string`/`std::tolower`/
`std::rotate`. A second, unrelated host difference is worth recording because it shows up in the build: B has
the OpenSSL development headers, so 75 `common/`/`app/`/`tools/` translation units get
`-DCPPHTTPLIB_OPENSSL_SUPPORT` on B and not on A, and B generates three test translation units A does not
(453 vs 450 compile commands). None of those are ggml.

**7. Verdict: functionally equivalent, and now it is a measurement.** The evidence chain is: identical source
bytes → identical compiler binary → identical command line for the differing units → 148/150 objects
identical → **all GPU device code identical** → the differing host functions are libstdc++ inlining sites.
To make "equivalent" something other than an inference, one runner binary (`a536eca1…`, byte-identical on
both ends) was run on each box with **that box's own libggml-hip**, same prompt, `--ngl 99`, greedy `-n 16`:
both produce ids `48ed5e045be53d2f` and both write a 3,219,456-byte logits dump with sha256
`c957eca747f7c90d`. Bit-identical output from two builds whose `.text` is not bit-identical.

**8. What this unlocks, and the standing rule.** The GPU backend is no longer a blocked axis: a differing
`libggml-hip` hash is *expected* and harmless, and the honest way to report a GPU leg is to name the pair.
Standing rule from here on: **every leg that uses the HIP backend records both `libggml-hip` hashes** — as of
this round they are `85b76cd2…` (A) and `14f26248…` (B). The companion rule is the one this round had to
learn the hard way: a GPU leg must also record that its timing synchronized (see addendum 29).

**9. What this does not fix.** The two boxes still build different bytes. Making them identical means either
installing `gcc-16` on A or pinning clang's `--gcc-toolchain`; neither is done, because with the verdict above
the difference costs nothing measurable. If a future result ever needs byte-identical GPU libraries (e.g. a
hash-based cache or a signed artifact), that is the lever.

## Addendum 29 — TP runs on the GPU backend and passes the gate, and the GPU is where its win disappears (2026-11-30, round 32)

**1. An instrument bug had to be fixed first, and it invalidated the first number.** The first `--ngl 99`
single-machine leg reported **1435 tok/s** on a 7B-parameter MoE — physically impossible. Root cause:
`llama_context::decode()` ends with its `synchronize();` **commented out**, so on the GPU backend
`llama_process()` returns once the graph is submitted and `PIPE` was measuring submission time. `runner` now
calls `llama_synchronize(ctx)` inside the timed window for the prompt graph and for every decode step, and
prints `TIMING_SYNC on=1 ngl=<N>` so a run states its own discipline. The CPU reference was re-measured under
the same rule, so the two arms are comparable; the R1 gate re-ran on the new binary and is unchanged
(`eee3ff509317c630`, 120 B, 32/32 ids `da3c53107fa4cbf6`).

**2. The gate passes on the GPU.** olMoE `q4_k_m`, `--ngl 99`, greedy `-n 16`, 16 threads: TP=2 with the expert
FFN slice produces ids `48ed5e045be53d2f` on four clean legs — equal to the **GPU single-machine reference**
and also equal to the **CPU single-machine reference** (the two backends agree on this model's greedy ids).
The ranks agree bit-for-bit with each other; logits are `rel=2.949e-02` against the reference (rounds 29–31
measured 2.440e-02 on CPU — same class, ids unchanged). The negative control still fails as required
(cli `800dd82c…` vs srv `cab95a05…`, `RANKS_AGREE=0`, `calls=0`).

**3. And the win does not transfer.** Three-leg medians (p50 ms/token): GPU single machine **4.973 / 4.977 /
4.979**, GPU TP **4.939 / 4.936 / 4.924**, CPU single machine 7.964 / 7.588. TP is 0.04–0.06 ms better on p50
and 3–5% *worse* on tok/s (174–179 vs 183–185), because mean/p99 carry the collectives: 256 calls,
2,588,672 B, p50 17 µs, `coll_us_per_graph` 310–431 µs, 6.3–8.7% of the step. On CPU the same split bought
1.47 ms/token of compute (round 29); on the GPU the compute it removes is small and the 16 collectives are not.
This is a negative result about R4's *speed* claim on this backend, and it is the second time the arithmetic
has said the lever is round trips, not bytes.

**4. Two of five GPU TP legs aborted on the dead-rail deadline.** `COMM_FAIL tag=moe.blk.15.moe_tp
bytes=8192 polls_us=100047…100086 what=completion timeout on rail enp101s0d1`, with the peer's prompt graph
at 259–261 ms against 86 ms on the legs that survived, i.e. the 100 ms window cannot tell "the peer is slow"
from "the rail is gone". `--tp-poll-ms 500` fixes the leg (`max_us` 937 / 550). Round 24's warm-up warms the
transport, not the GPU's first-touch kernel cost, and the prompt graph's `step 0` lands inside the window.
Next: either a 500 ms deadline for GPU legs, or one dummy decode before the real prompt.

**5. R4's memory step: the accounting works, the routing mask is wrong.** `apply_tp.py` v6 loads only this
rank's half of `up_exps`/`gate_exps`/`down_exps` — the expert axis is GGML's outermost, so the half is a
contiguous byte range and the loader reads nothing else. Measured: `weights_bytes_loaded=1,950,351,360` B per
rank over 48 tensors (32 of 64 experts), and on the CPU backend `VmRSS` after load falls from 4,476,948 kB to
2,578,784 kB (−42.4%). The ids gate **fails** (`b3bc34ea…` on GPU, `6615e4d8…` on CPU, rank agreement intact,
`rel=1.052`), so the routing rewrite — local ids + a 0/1 mask multiplied into the router weights — is wrong,
while the loader and the collective are right. The negative control (`--tp-no-comm`) still disagrees between
ranks. r32-gates.md §3.3 lists the three experiments that isolate it, starting with "mask only, no sharding":
if an identity mask changes the ids, the fault is in the custom ops, not in the load.

## Addendum 30 — v6's routing mask read a view as if it were packed; v7 passes the gate on both backends (2026-11-30, round 33)

**1. The root cause, measured.** `build_moe_ffn()` gets `selected_experts` from `ggml_argsort_top_k()`, and
that function returns `ggml_view_4d(argsort, k, …)` — the rows of a token are 4 bytes apart, two tokens are
`n_expert*sizeof(int32) = 256` bytes apart, while `ggml_nelements()` counts only `k = 8` per token. v6's mask
walked it with `ggml_nelements()` and a linear index, so in a 5-token prompt row `r` was read from byte
`32r`, i.e. **token 0's sorted slots `[8r, 8r+8)`**: rows 1–4 read experts that are not even in token 0's
top-8. The write side was fine — `ggml_map_custom1()` output is `ggml_dup_tensor()` = `ggml_new_tensor()`,
packed — so only the read was broken, and only for `n_tokens > 1`. The prompt graph is exactly the pass that
fills the KV cache, which is why round 32's failure was total (`rel=1.052`) yet symmetric (both ranks agreeing)
and backend-specific (CPU and GPU each wrong in their own way).

**2. The fix (`apply_tp.py` v7, +69/−13 lines of `llama-graph.cpp`).** `llama_tp_shard_map()` addresses both
sides through `nb[0..3]`, so a strided view input and a packed dup output are both handled. `llama_tp_shard_dump()`
prints the first two calls of the id remap under `TP_SHARD_DBG=1`, and that print is the evidence, not a claim:
`ne=8x5 nb_in=[4,256] nb_out=[4,32] base=0/32`, rows `5,14,61,18,6,38,19,0` and `5,18,14,6,41,38,52,61` (two
different tokens), and the two ranks' 0/1 masks are bitwise complements. `libllama a8ad09ef5e07a06b`,
`runner d783b7f1a8a58221`, `llama-graph.cpp a33689e44ae39947` — byte-identical on both ends.

**3. The gate passes on both backends.** `moeshard` (expert-dim load, no intermediate-dim slice): three GPU
legs and three CPU legs, ids **`48ed5e045be53d2f`** on all of them, equal to the single-machine GPU reference
and to the single-machine CPU reference (the two references agree on ids; their logits differ by backend:
`c957eca747f7c90d` vs `d808a816dde28f5f`). `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `rel` 2.263e-02 (GPU) /
4.201e-02 (CPU) against the same-backend reference — that gap is designed in: the eight slots' partial sums
are now split by rank and added afterwards, which is a different re-association from v4's n_ff split (1.871e-02).
The tightest top-1/top-2 margin moves from 0.282 (reference) to 0.228 (GPU shard) at step 9, and to 0.0926 on
CPU: the 16 ids hold, the margin is thinner. The negative control still fails (`2813e27b…` vs `551bc526…`,
`RANKS_AGREE=0`, `calls=0`, `rel=8.386e-01`).

**4. The memory half is unchanged.** `weights_bytes_loaded=1,950,351,360` B per rank, `sharded_tensors=48`,
`experts_total/local=64/32`; CPU-backend `VmRSS` (read from `/proc/self/status` at three named points)
**4,476,896 → 2,578,768 kB at `after_load`** (−1,898,128 kB, −42.4%), 4,482,224 → 2,587,440 kB at `before_exit`.
The program's own byte count and the kernel's delta agree to 0.34%. On the GPU backend `VmRSS` moves by +6 MB
only — the weights live in VRAM, so this instrument cannot see the saving; a `rocm-smi` sampler is required
before any GPU-memory claim.

**5. The speed half is a negative result, and its mechanism is now measured rather than argued.** Same binary,
same prompt: GPU single-machine reference **4.976** (3-leg median), `noslice` plumbing control 4.977 and
**byte-identical to the reference** (`ndiff=0`), v4 intermediate-dim slice 4.947 (3 legs), **v7 expert-dim
load 6.352** (3-leg median, p99 12.6–13.1 vs 10.2). CPU: 7.580 reference vs 7.678 load, i.e. indistinguishable
(±0.5 ms across legs). So the expert-dim load is 27.7% slower than single machine (+1.377 ms) and 28.4% slower
than the other two-machine split (+1.405 ms). Of that gap only 0.21–0.34 ms is collectives (decode `coll_us_p50`
484–589 µs vs 245–279 µs); the rest is the two CPU-side nodes per layer (D2H/H2D, scheduling). The deeper
reason is that this axis **does not remove arithmetic**: every rank still computes all eight slots and
multiplies half of them by zero.

**6. A new piece of evidence for Addendum 28.** The `noslice` leg ran rank 0 on 395-A and rank 1 on 395-B,
each linked against its own `libggml-hip` (`85b76cd2…` vs `14f26248…`), and reproduced the single-machine
395-A reference bit-for-bit (`ndiff=0`). "Functionally equivalent, not two implementations" now holds at the
generation endpoint across two machines, not only within one.

**7. Next.** R4's second half is the arithmetic: fold the non-local slots out of the graph instead of zeroing
them, so each rank computes ~4 slots rather than 8. Until that exists, this axis is a memory win and a speed
loss on GPU. Also worth making permanent: extend `TP_SHARD_DBG` into a per-layer reconciliation against
`MOE_TRACE`'s global ids, so "the read is right" becomes a regression instead of a one-off inspection.

## Addendum 31 — the two `libggml-hip` builds are one implementation: an ELF-level verdict, and the GPU backend is unlocked (2026-11-30, round 34)

**1. Why this addendum exists at all.** Addendum 28 concluded "functionally equivalent, not two
implementations" from the object level (148 of 150 objects byte-identical, the two that differ being the TUs
that inline libstdc++ headers) plus one same-machine generation endpoint that matched bit for bit. The round
objective asked for the missing piece by name: compare the *section tables*, `.comment`, and the *embedded
absolute paths* of the two shipped libraries, and only then decide. Addendum 29/30 kept printing a hash pair
next to every GPU number without a written rule for what the pair means; this addendum supplies the rule.

**2. Method.** Nothing was rebuilt: both boxes still carry the tree produced in round 32 from one tarball at
one path, and both libraries are the ones the legs actually link. For each library: `readelf -SW` parsed into
(name, type, addr, off, size, entry size, flags, alignment); sha256 of every section's bytes via `objcopy
--only-section` (so "differs" is measured per section, not inferred from the file hash); `.comment` of the
library and of the two differing objects; note sections; `readelf -dW` (NEEDED/SONAME/RPATH/RUNPATH);
`nm -D --defined-only` (exported name + size); every absolute path string; debug-section presence. Then the
same dumps are diffed here. Script: `e3/scripts/r34_hipmeta.py`, `e3/scripts/r34_hipdeep.py`.

**3. What is identical.** `.comment` (same `AMD clang version 24.0.0git` and same `AMD LLD 24.0.0`, same commit
id), the dynamic table's NEEDED list and SONAME, the runpath (byte-identical, because the build directory is the
same directory name on both ends), all 301 embedded absolute path strings (identical *sets*, so no build-path
variable leaked into one of the two), zero debug sections in both, and no build-id note in either. Of the 31
sections, 11 can be extracted with `objcopy` and are byte-identical — `.hip_fatbin` (the device code),
`.hipFatBinSegment`, `.data.rel.ro`, `.got`, `.plt`, the init/fini arrays, `.gnu.version` — while `.shstrtab`
and `.symtab` cannot be extracted but carry the same size on both ends, and `.strtab` is 126 B larger on one of
them, which is the shadow of the renamed symbols under §4 (a).

**4. What differs, and the two causes.** 13 sections differ, all of them traceable to one of two things:

* **(a) seven template instantiations got a new comparator type.** The exported name sets each have seven
  members the other lacks, and they are the same seven `std::` algorithms: `__introsort_loop`,
  `__final_insertion_sort`, `__unguarded_partition_pivot`, `__adjust_heap`, `__make_heap` over
  `vector<int>` and `vector<pair<long long,long long>>`. On one box the last template argument is
  `__gnu_cxx::__ops::_Iter_less_iter`, on the other it is `std::less<void>` — libstdc++ 16 replaced the internal
  comparator type with `std::less<>` in these algorithms. Same algorithm, same ordering, different spelling.
  This single fact accounts for `.dynstr` (+126 B), `.strtab` (+126 B), `.dynsym`, `.gnu.hash`, `.dynamic`,
  `.rela.dyn`, `.rela.plt`, `.got.plt` and `.gnu.version_r`: same entry counts, same sizes, different bytes —
  references to renamed symbols, not new code.
* **(b) three string literals exist in one build and not the other.** They are `"Device %d: %s"`,
  `"The following devices will have suboptimal performance due to a lack of tensor cores:"` and the
  `"Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual …"` hint. All three sit in
  `ggml_cuda_init()` inside a block guarded by
  `ggml_cuda_highest_compiled_arch(TURING) >= TURING && !turing_devices_without_mma.empty()`, and
  `turing_devices_without_mma` is only ever filled under `#if !defined(GGML_USE_HIP)` — i.e. **in a HIP build the
  block can never execute**. One compiler proved the vector empty and dropped the block and its literals
  (`.rodata` −256 B, `.text` −112 B, `.gcc_except_table` −16 B, `.eh_frame` −8 B); the other kept dead strings.
  No warning is lost that this build could ever have printed.

**5. Verdict.** One implementation. Every difference is either a renamed template argument from the libstdc++
version that each box's clang happens to resolve (c++/15 vs c++/16) or dead-code elimination of an NVIDIA-only
branch in a HIP build. There is no third category: no differing `.hip_fatbin`, no differing device-code
segment, no build-path variable, no debug info, no new or missing exported *semantics*. The empirical half was
already in place and is now redundant rather than load-bearing: bitwise-identical logits at the GPU generation
endpoint within one machine (Addendum 28) and across the two machines, each running its own library
(Addendum 30 §6).

**6. The GPU backend is unlocked.** From this round on, GPU-backend results are citable without a
"but the libraries differ" caveat, under three standing conditions:
* every GPU leg records the `libggml-hip` pair it resolved. Since round 34 the gate script prints
  `LIBGGML_HIP_SHA` plus the resolved `libstdc++` from `ldd` on the actual binary, so the pair is evidence
  rather than recollection (round 34: `85b76cd2…`/83,676,544 B on one box, `14f26248…`/83,676,296 B on the
  other, `libstdc++` `5bb0d213…`);
* the unlock is per *build*, not permanent: these are the hashes of one clean build of one tarball. A rebuild
  can produce a new pair, and the pair is then the thing to re-check first if two ends ever disagree;
* if a future leg produces a bitwise difference, the order of suspicion is: (1) the hash pair, (2) the
  compiler's libstdc++ include path, (3) the source. Never the reverse.
An optional way to make the pair collapse to one hash is to pin `--gcc-toolchain` to the older headers on one
box (or install the newer ones on the other); it is cosmetic for this project and is not done, because the
identity argument no longer depends on it.

**7. What this addendum does *not* claim.** It does not say the two files are interchangeable artifacts — they
are not byte-equal, and a packaging story that assumes one hash across both machines would be wrong. It says
the *behaviour* of the shared library, on every path these runs execute, is the same implementation, and that
the places where the bytes differ are named above rather than averaged away.



## 32. Addendum 32 — the n_ff half at load time: wired, verified on the bytes, and not running yet

**1. The question this answers.** Addenda 29 and 30 left R4 with two arms that each hold one half of the
trade: the graph view of `n_ff` (v4) halves the expert arithmetic per rank and keeps every expert weight
resident; the expert-axis load shard (v6) halves the resident expert bytes and keeps all eight slots of
arithmetic. R4's claim was supposed to be "both", and until an arm has both, the honest statement is
"memory -1.86 GiB per rank, pipeline +28% slower".

**2. Why this is not v4 and v6 glued together.** v6 could treat "my half" as one contiguous file range only
because the expert axis is GGML's outermost one. The intermediate dimension is not: for `up_exps`/`gate_exps`
it is dim 1 (a contiguous run of rows per expert), and for `down_exps` it is dim 0 — the contraction axis,
which is quantised in 256-element blocks, so a rank's half is the first `n_ff/world` elements of every row
and has to be assembled row by row. `--tp-shard-nff` therefore does per-expert reads (one contiguous run for
up/gate, one whole-expert read plus a per-row copy for down) and hands each expert's half to the tensor with
`ggml_backend_tensor_set()`, which is the same call for a host and for a device buffer. Because such a half
is not backed by any single file range, the arm forces the load mode to `NONE`; the loader *refuses* (throws)
if it is ever handed a mapped tensor instead of writing into the mapping.

**3. The graph-side rule this addendum makes permanent.** A load-time half must never be re-viewed. With
`axis == 2` the v4 view block is skipped and the three expert GEMMs run on the half-size tensors; the
AllReduce after the slot sum is still what completes the layer. Slicing a half-size tensor a second time
quarters it: the shapes stay legal and the numbers stay plausible, which is exactly the failure class
Addendum 8 caught with `set_tensor_backend` and round 24 caught again with a mis-addressed gather. The graph
now checks the conditions instead of assuming them (merged gate/up, expert biases, the host slot cache,
`weight_before_ffn`) and warns per layer, and the v5 in-layer probe is skipped when there are no full
matrices left in the process to compare against.

**4. What is verified.** The loader read the right bytes, and that is checkable from a run's own log: for one
`--ngl 99` leg the plan lines give `blk.3.ffn_down_exps` 1,179,648 -> 589,824 B per expert (576 -> 288 B per
row, 4x144 => q4_K), `blk.0.ffn_down_exps` 1,720,320 -> 860,160 (840 -> 420 B per row, 4x210 => q6_K — the
same model ships two quant types for `down`), and `blk.15.ffn_up_exps` 1,179,648 -> 589,824 (1152 B per row,
1024 -> 512 rows). All 48 shard tensors were assembled, the last one at file offset 4,201,256,544 of
4,213,511,776.

**5. What is not.** The process then dies with `SIGSEGV` (`si_addr=NULL`, a null dereference, not an assert
and not a stack overflow) in `llama_model::load_tensors()`, after `load_all_data()` returns and before the
runner's first post-load sample. It reproduces with `--ngl 0` and with `--ngl 99`, on both ranks, in
0.64-0.67 s, and the same binary runs `moeshard` (with and without `--load-mode none`) to completion, so the
load mode is not the variable. The three candidates are written down with their tests in
`e3/artifacts/r35-gates.md` section 3; the cheapest is a stale `nb[]` on the reduced tensor, which is
invisible when the reduced dimension is the outermost one and therefore was never exercised by v6.

**6. The statement this addendum refuses to make.** It does not say the n_ff axis is available, and it does
not say R4 wins on both axes. Both stay false until the crash is fixed and one leg prints a VRAM number at
the v6 level together with a pipeline at the v4 level.

**7. One negative conclusion, recorded so it is not retried.** Folding non-local slots out of the graph (the
EP-style "each rank computes only the slots it owns") is not reachable with a static GGML graph: the slot
dimension is a fixed `n_tokens x n_expert_used` shape, so a rank either computes a slot and multiplies it by
exactly 0.0f (v6), or it would have to compact dynamically. Arithmetic per rank therefore cannot be reduced
by that route; it is reduced by cutting the intermediate dimension, which is what v4 does and what v8 is
trying to make free of residency.

## 33. Addendum 33 — the null call was the collective hook, and R4 now holds both axes on one arm (2026-11-30, round 36)

**1. What Addendum 32 got wrong.** It reported the v8 crash as "after `load_all_data()` returns and
before the runner's first post-load sample" and listed three candidates, all of them in the loader.
The model loaded fine. The crash is inside `llama_init_from_model()`, in the reserve graph that the
context constructor builds before the runner installs anything of its own, and it is a **jump to
address 0** — `rip=(nil)` in the interrupted context — not a null-ish load.

**2. How it was named without a debugger.** Neither host has gdb or lldb and the shipped `libllama`
is a Release build. `backtrace()` from inside a `SIGSEGV` handler is not a tool here: it returned
two frames, the handler and the libc trampoline, because unwinding stops at the signal frame. What
works is a `SA_SIGINFO` handler that reads `REG_RIP` out of the `ucontext_t` (and `dladdr`s it), plus
one `LLAMA_LOG_WARN` per step of the path: `CTXSTAGE` in `llama-context.cpp` and `CTXSTAGE2` in
`llama-model.cpp` / the head of `build_moe_ffn`. The trail stopped one line after
`CTXSTAGE2 moe_ffn il=0 … up=[2048,512,64] gate=[2048,512,64] down=[512,2048,64]`, which also proved
the loader had produced exactly the shapes v8 intended. Rule for the next crash of this kind: get the
RIP first, then print milestones; three hypotheses about a frame one has never seen cost a round.

**3. The cause and the fix (v11).** `--tp-shard-nff` configures the shard *before* the load — that is
its whole point — but `g_tp.fn`, the collective hook, is only installed after
`llama_init_from_model()` returns. v8's graph branch was `g_tp_shard.axis == 2`, so the reserve graph
took the half-tensor path and then ran `moe_out = g_tp.fn(ctx0, moe_out, …)` with a null hook. v4's
condition had always carried `g_tp.fn != nullptr`; v8's copy dropped it. The condition is now
`g_tp_shard.axis == 2 && g_tp.world > 1 && g_tp.fn != nullptr`. This is not a workaround: a reserve
graph sizes buffers and never executes, and because a load-time half satisfies
`up->ne[1] == down->ne[0]`, the plain whole-arithmetic path still type-checks there while the decode
graph takes the half path. The permanent rule for every later shard axis: **a load-time half may arm
the graph's arithmetic, never the graph's transport.**

**4. R4's claim now has one arm behind it.** Same prompt, greedy `-n 16`, olMoE `q4_k_m`, 3 legs per
TP arm on the GPU backend, third leg identical in all of them:

| arm | p50 ms/tok | tok/s | VRAM per rank |
|:--|--:|--:|--:|
| single machine, `--ngl 99` | 4.973–4.980 | 183.2–184.8 | 4299.2 MiB |
| `moe` (v4 graph view) | 4.931–4.947 | 177.4–178.3 | 4299.2 MiB |
| `moeshard` (v6 expert shard) | 6.280–6.307 | 141.7–142.2 | 2439.2 MiB |
| `nff` (v8 n_ff shard) | **4.624–4.675** | **184.9–189.1** | **2439.2 MiB** |

Half the resident expert bytes and *more* than `moe`'s arithmetic at the same time: −1860.0 MiB
against `moe`, −0.30 ms on the median step and +4.2…6.4% tok/s against `moe`, −1.65 ms / +30% against
`moeshard`, and not slower than the single machine. `ids 48ed5e045be53d2f` on all 13 correct legs
equals both single-machine references, `RANKS_AGREE=1`, and the `--tp-no-comm` control still produces
two different id vectors with `calls=0`. The v8 arm's `rel=2.949e-02` is the same re-association v4
shows, not a regression.

**5. What "each end holds only its half" measures on each backend.** On the GPU backend it is a
device number (4299.2 → 2439.2 MiB) and **VmRSS cannot see it**: all four GPU arms land within 8 MB of
each other at `after_load`. On the CPU backend the same arm is visible in `/proc/self/status`:
2,580,432 kB per rank versus 4,477,068 kB for the single machine, i.e. **−1.81 GiB (−42.4%) per rank**,
with the gate still passed — and the CPU-backend TP arm is a positive result for the first time
(6.042 vs 7.631 ms/token, 159.6 vs 130.6 tok/s). Both readings belong next to the VRAM number; quoting
only one of them would be picking the flattering half of the evidence.

**6. The metric gap this exposes.** `weights_bytes_loaded` counts **sharded tensors only**, so
`moeshard` and `nff` report the same 1,950,351,360 B while holding it in different tensors (32 of 64
experts versus half of every expert's intermediate dimension). The axis field has to be read with the
number, and a leg cannot say "this rank loaded 2.26 of 4.21 GB" without inferring it. A total-bytes
counter in the loader is the next instrument, not a rewrite of this one.

## 34. Addendum 34 - the denominator, a mixed tier, and a correction to Addendum 33's rel column (2026-11-30, round 37)

**1. Addendum 33 §6 is closed: the loader now counts every tensor.** `weights_bytes_loaded` is bumped
where a *sharded* tensor is read, which answers "what did the shard save" and nothing else — `moeshard`
and `nff` printed the same 1,950,351,360 B for two different cuts, and the single machine and `moe`
printed 0. v12 adds `llama_tp_weights_count()`, called once per file-backed tensor the loader
materialises (mapped or copied, sharded or not) and exported as `llama_tp_weights_all()`. The runner
prints it on a `WEIGHTS` line of its own so the single-machine reference carries it too, because
`TP_MOESTAT` only exists when world > 1:

    ref / refcpu / moe            bytes_all 4,211,730,432   bytes_sharded 0
    moeshard / nff / nff mix8     bytes_all 2,261,379,072   bytes_sharded 1,950,351,360

The difference is **exactly** the shard-only counter's value, so the two counters now prove each other,
and "each rank holds 2,261,379,072 of 4,211,730,432 B (53.7%, 1,859.9 MiB less)" is read off a run
instead of inferred from VmRSS - which on this APU cannot see device memory at all. The counter is
defined on tensors, not on file size: the file is 4,213,511,776 B and the 1.78 MB between it and the
tensor sum is GGUF metadata and alignment.

**2. The mixed tier is the arm where both memories move.** Round 36 measured the two extremes
(`--ngl 99`: 2439.2 MiB device / 417 MB host; `--ngl 0`: 1536.8 MiB UMA / 2,580 MB host) but never a leg
that pays both. `--ngl 8` on olMoE (8 of 16 layers on the device), one leg per arm:

| arm | p50 ms/tok | tok/s | device used | VmRSS `after_load` |
|:--|--:|--:|--:|--:|
| `ref` mixed | 6.248 | 140.2 | 3462.2 MiB | 2,664,504 kB |
| `nff` mixed (2 legs) | 5.430 / 6.230 | 164.1 / 144.3 | 1542.2 MiB | 1,609,188 / 1,609,096 kB |

-nff- holds **1,055,316 kB less host RSS (-1.006 GiB, -39.6%)** and **1920.0 MiB less device** at the
same time, and is not slower than its reference in this sample. That is the first leg form in which
R4's memory claim and R4's speed claim are not answering questions about different halves of the
machine. Two legs are a direction, not a number.

**3. A correction to Addendum 33 §4.** That section quoted `rel=2.949e-02` for every TP arm and called
it "the same re-association v4 shows". The number is real but it was measured against the wrong
reference: the gate script computed the reference path as `/tmp/r36-ref-ngl$NGL.logits` **before** the
`refcpu` branch forced `NGL=0`, so the CPU reference leg overwrote the GPU reference's file. Round 36's
`/tmp/r36-ref-ngl99.logits` holds `d808a816dde28f5f`, which is round 37's *CPU* reference, not its GPU
reference `c957eca747f7c90d` (the value round 32 recorded for the GPU reference; the two rounds' TP
logits are byte-identical, so no computation changed, only the file that was compared against).

Re-derived on one leg against three references (`e3/state/r37-relcheck.txt`):

| comparison | rel |
|:--|--:|
| `nff` vs CPU reference | 2.949e-02 - round 36's number, reproduced exactly |
| `nff` vs GPU reference | **1.871e-02** - the TP re-association, correctly attributed |
| GPU reference vs CPU reference, no TP at all | 3.087e-02 |

So the construction's own cost on the GPU backend is 1.871e-02 and it is *smaller* than the difference
between the two backends' references. The gate script now resolves the reference path after the `MODE`
case block and names the CPU reference separately, so the two cannot overwrite each other again.

**4. `libggml-hip` - no re-judgement, plus the runtime half of Addendum 31.** The pair this round ran on
is byte-for-byte the pair Addendum 31 judged (A `85b76cd2…` 83,676,544 B, B `14f26248…` 83,676,296 B);
nothing under `ggml/src/ggml-hip/` was touched and the build script prints the hash before and after the
rebuild on both ends to check that rather than assert it. What is new is the runtime statement:
`RANK_LOGITS_BITWISE=1` on all 11 TP legs means the two ends, each executing its own build of that
library, produced bitwise-identical 804,864-float logit vectors, including the MoE arithmetic this
round's shard changes. A 248-byte build difference that cannot perturb one bit of the result is
functionally equivalent for this workload, which is all Addendum 31 claimed.

The two variables Addendum 28/31 blamed for the pair were re-checked read-only this round:
the compiler is the same build on both ends (`AMD clang 24.0.0git bdc35841…`, `clang++` sha
`72967e6bb7977da4`) and the standard-library headers are still asymmetric (A resolves
`/usr/include/c++/15` only, B has both `15` and `16`), i.e. the root cause is unchanged and
nothing new entered the difference. Nothing under `ggml/src/ggml-hip/` was rebuilt, so the
legs ran on the libraries Addendum 31 judged.

**5. The two shard cuts are the same function, bit for bit.** `moe` (v4: whole tensors resident, the
graph views half of each expert's `n_ff`) and `nff` (v8: the loader read only that half) produce
identical logits - `ab41e8bfe6a00d00` on both ranks and on both arms, and identical to round 36's legs
of the same arms. `moeshard` differs (`38243a139cefdbb5`) because zeroing foreign experts re-associates
the slot sum. This is the check that makes "the load-time half costs nothing numerically" a fact rather
than an expectation.

**6. What is not established.** A tok/s advantage of `nff` over the single machine: p50 says -5.5%
(4.698 vs 4.972 median of three) while tok/s says +0.2% with overlapping ranges, because `nff`'s p99 is
not smaller than the reference's and tok/s covers all 15 steps. Pooled with round 36 (different binary,
byte-identical logits) the p50 gap is 0.24-0.30 ms over 6 legs each and stable; the gap against `moe`
(-0.239 ms, -4.8%) and against `moeshard` (-1.670 ms, -26.2%) is outside the leg spread. Eight legs per
arm before either is quoted as a characteristic.

## 35. Addendum 35 - the ledger's planned half, a gate on the milestones, and eight legs per arm (2026-11-30, round 38)

Round 37 closed with two items that were code rather than measurement: the weight ledger
could only be read as the difference of two differently-defined counters, and the v9/v10
milestones were compiled in, i.e. paid for on every timed arm. v13 does both, and the
round then used the clean binary to settle the one number round 37 had to leave open.

**1. The plan's side of the ledger.** `llama_tp_weights_note_plan(file, resident)` is called
once per sharded tensor where the plan is registered (`create_tensor`), with the whole
tensor's bytes and the reduced `ne[]` the loader is about to allocate;
`llama_tp_weights_shard_file()` and `_shard_resident()` export the sums. v12's `bytes_all`
remains the observed side, so the run carries both and the gate checks them against each
other. Measured (`e3/state/r38-ledger.txt`):

| arm | `bytes_all` | `unsharded` | `shard_resident` | `shard_file` | `saved` | held % of file |
|:--|--:|--:|--:|--:|--:|--:|
| `ref` | 4,211,730,432 | 4,211,730,432 | 0 | 0 | 0 | 100.000 |
| `nff` / `moeshard` / `combo` | 2,261,379,072 | 311,027,712 | 1,950,351,360 | 3,900,702,720 | 1,950,351,360 | **53.692** |

So one rank holds 53.692% of the tensor bytes: all 311,027,712 B of non-expert weights
plus exactly half of the 3,900,702,720 B the 48 expert tensors cost whole. The 1,781,344 B
to the GGUF file is metadata/alignment, identical on every arm. The two shard cuts
(`nff`: n_ff axis; `moeshard`: expert axis) have **identical ledgers and different logits**
(`ab41e8bfe6a00d00` vs `38243a139cefdbb5`), which is why both a byte counter and a logits
hash are printed: neither alone can describe a cut.

**2. The milestones were not costing time.** `E3_STAGE` in `llama-impl.h` routes the 13
v9/v10 sites through one `E3_CTXSTAGE` read per site, off by default. On the single-machine
arm: 209 milestone lines per leg when on, 0 when off; p50 4.973 vs 4.979 ms (-0.006 ms,
-0.12%), p99 9.623 vs 9.803 - both inside the leg spread, and in the "faster with logging"
direction, which is what a null result looks like. Gating it was hygiene (log noise), not
an optimisation; Addendum 34's "288+418 lines per leg" was never a cost estimate.

**3. Eight legs per arm: the 0.3 ms is real and the tok/s advantage now survives
separation.** One binary (`runner 02f0131c1ff07b02`, `libllama 722c6c110d729918`,
byte-identical on both ends; `libggml-hip` unchanged at A `85b76cd2...` / B `14f26248...`),
milestones off, same prompt, greedy -n 16 (`e3/state/r38-timing.txt`):

| arm | p50 ms/tok median [min..max] | p99 | tok/s median [min..max] | VmRSS | device |
|:--|:--|:--|:--|--:|--:|
| `ref` single machine (n=8) | 4.979 [4.976..4.983] | 9.803 [9.678..10.582] | 184.293 [181.911..184.613] | 409,564 kB | 4299.2 MiB |
| `nff` TP=2 (n=8) | **4.646 [4.639..4.657]** | 10.553 [9.672..11.242] | **187.873 [185.039..191.322]** | 417,374 kB | **2439.2 MiB** |

p50 -0.332 ms (-6.67%) with **disjoint** ranges; tok/s +3.580 (+1.94%) with **disjoint**
ranges. p99 is not better (10.553 vs 9.803, overlapping): `nff` wins the median, not the
tail. This is the first round where the tok/s claim is not "overlapping intervals".

**4. `--tp-moe 1 --tp-shard-nff 1` is redundant and should be removed, not documented.**
Two legs: logits byte-identical to plain `nff` (`ab41e8bfe6a00d00`), identical `WEIGHTS`,
identical `TP_MOESTAT` except `moe=1`/`moe_sliced=32`, p50 4.643 [4.638..4.647] vs
4.646 [4.639..4.657]. The graph counts blocks it was told to slice after the loader already
halved them; the two flags are one arm. Recorded so the next round can make the CLI reject
the combination instead of warning about it.

**5. The mixed-tier ladder says where the saving can and cannot show.** One leg per cell:

| `--ngl` | ref VmRSS | nff VmRSS | dHost | dHost % | ref dev | nff dev | dDev | dP50 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4 | 3,639,500 kB | 2,125,012 kB | -1.444 GiB | -41.6% | 3446.4 | 1525.9 | -1920.5 | -11.6% |
| 8 | 2,664,520 kB | 1,609,320 kB | -1.006 GiB | -39.6% | 3462.2 | 1542.2 | -1920.0 | -21.0% |
| 12 | 1,689,260 kB | 1,093,596 kB | -0.568 GiB | -35.3% | 3478.1 | 1781.2 | -1696.9 | -11.8% |
| 99 | 409,564 kB | 417,374 kB | +7,810 kB | +1.9% | 4299.2 | 2439.2 | -1860.0 | -6.7% |

The host saving shrinks with `ngl` and is gone at full offload, where the weights are
device memory and the shard's 1.95 GB was never going to appear in VmRSS (both arms sit at
~0.41 GB, `nff` 8 MB higher from the load-mode-none assembly buffers). The device gap is
roughly constant (-1.86 to -1.92 GiB, -1696.9 MiB at `ngl 12`), i.e. it is the shard's own
footprint, not a function of how many layers are offloaded. No knee point is claimed: one
leg per cell shows direction, not a curve.

**6. v13 is numerically transparent.** Six logits files are byte-identical to round 37's
on the previous binary: GPU reference `c957eca747f7c90d`, CPU reference
`d808a816dde28f5f`, `nff` `ab41e8bfe6a00d00`, `moeshard` `38243a139cefdbb5`,
`nff --ngl 8` `24c34bb01d40b3a6`, `ref --ngl 8` `f1eab4a0e56ac4be`. Two builds, same bits.
Correctness: 29 non-negative legs ids `48ed5e045be53d2f` (equal to both single-machine
references; the CPU-vs-GPU logits rel is 3.087e-02 with ids equal), every TP leg
`RANKS_AGREE=1` and `RANK_LOGITS_BITWISE=1`, negative control `800dd82cc4188b83` with
`calls=0`, 30/30 `LEDGER_GATE=1`.

**7. Not established.** No knee point (one leg per cell); `nff`'s tail is not smaller;
`moeshard` is still slower than `nff` (6.376 vs 4.646) on the same ledger, so the memory
axis and the speed axis still point at different cuts; and all of it is one model, one
prompt, 16-token generations on the 124 GB machines. Nothing was attempted on 395-B's
247 GB model (frozen) and G12's sixth shard was not touched.

## 36. Addendum 36 - the router dump becomes a check, and the routing mask gets a price (2026-11-30, round 39, local)

**Why this round is code, not a re-check.** Rounds 36-38 left two things on the list that
only code could close: TP_SHARD_DBG had never been joined to MOE_TRACE in a script (round
37's item 4), and round 38's own next-step list began with "delete the redundant flag
combination". Both are one patch. The measurement that came with them answers round 38's
open "why is `moeshard` 1.73 ms slower than `nff`" with a number and a mechanism.

**1. The v7 dump printed a tensor before it was written.** `llama_tp_shard_ids_cb()`
called `llama_tp_shard_dump()` *before* `llama_tp_shard_map()`. Every `out=` column
TP_SHARD_DBG printed since round 33 was the allocator's leftovers, which is why they
never looked like a relabeling. v14 swaps the call order.

**2. The dump line is now joinable.** It carries `step` (from
`llama_moe_trace::ubatch_seq()`, the same counter MOE_TRACE stamps), `layer` and `row`,
and `TP_SHARD_DBG=all` dumps every MoE layer of every graph (1 keeps round 33's two
calls). `e3/scripts/r39_route_check.py` joins the two files and asserts, per traced
decision, that the ids tensor the expert GEMMs consume equals the router's; and per
dumped row, that `out[i] = in[i] - base` for own experts and 0 otherwise. Result on one
`moeshard` leg: **241/241 single-row dumps read the router's ids, 316/316 rows obey the
remap** (1,232 own slots / 1,296 foreign), `verdict=1`. For the 5-token prompt the dump's
rows 1-4 do not match the trace's `token_pos` 1-4, so the row index is not a valid join
key for multi-token ubatches; those 75 rows are covered by the remap identity only, and
printing the ubatch position in the dump is the next round's item. Making that possible
needed one prerequisite: the build tree still had the pre-round-23 `llama-moe-trace.h`
(no `step`); the committed header (`2b6a488e`) is now on both ends.

**3. Two counters, two mechanisms.** `moe_sliced` counted the v8 load-time half as if the
graph had sliced, so every `nff` leg printed `moe=0 moe_sliced=32`. Now `moe_sliced` is
the graph slice, `moe_load_split` the loader's, `moe_layers` their sum, and `MOE_GATE`
checks the arm against the counter that should have moved. **`--tp-moe 1 --tp-shard-nff 1`
is refused** (rc=2 in 0.084 s, before the transport and before the load)-round 38
measured that pair as `nff` with an extra log field, so allowing it only taught readers to
quote `moe=1` for a run whose graph never sliced. `WEIGHTS.shard_pct` is renamed
`shard_share_of_held`: 86.246 and 53.692 answer different questions and one word was doing
both.

**4. Binary and transparency.** Both ends: `runner 12b849d3` (172,752 B),
`libllama 73c6c6f9` (6,079,584 B), identical; `libggml-hip` unchanged by the rebuild on
each end (A `85b76cd2` / 83,676,544 B, B `14f26248` / 83,676,296 B), so Addendum 31's
verdict stands untouched. All 12 positive legs give ids `48ed5e045be53d2f` (equal to both
single-machine references), the negative control `800dd82cc4188b83`, 16/16 `LEDGER_GATE`
and 15/15 `MOE_GATE` pass, and the timed arms land inside round 38's eight-leg intervals
(`ref` 4.979 / 184.246 tok/s, `nff` 4.663 / 185.752 against 4.979 [4.976..4.983] /
184.293 and 4.646 [4.639..4.657] / 187.873).

**5. The mask costs ~90 µs per layer on the GPU backend (derived).** Three legs per arm,
same ledger, same 2439.2 MiB device footprint: `nff` 4.663 -> `moeshard` 6.383 is
+1.72 ms/token, and `ref` 4.979 -> `moeshard` 6.383 is +1.40 ms **while doing the single
machine's own arithmetic**. `moe` (graph n_ff view, whole weights) sits at 4.936, i.e.
0.04 ms off the reference. So the expert-axis arm is slower not because of the cut but
because of the routing surgery: `(6.383 - 4.936) / 16 = 90.4 µs` per MoE layer for two
`ggml_map_custom1` ops on `[8, n_tokens]` ints. For scale, Addendum 24 priced one
graph-side collective at 40.6 µs. The mask runs in the CPU part of the graph and needs the
router ids host-side, so the reading is "two extra D2H/H2D round trips per layer" - a
hypothesis with a number, not a proved mechanism; the experiment that would separate it is
a `TP_NO_MASK` arm that feeds ids through unchanged and accepts wrong results.

**6. Instrumentation has a price, measured.** The same `nff` arm is p50 4.663 clean and
5.471 with MOE_TRACE + `TP_SHARD_DBG=1`; `moeshard` 6.414 clean, 6.828 with the full dump.
The route leg is therefore a measurement leg, never a timing leg (+0.81 ms / +0.41 ms).

**7. Not established.** `nff`'s p99 is still not better than the reference (9.898 vs 9.916
median, intervals overlap) - only the median and the total moved. The 90 µs/layer is a
difference of two arms and `moe` is one leg. The prompt rows of the route check do not
join. One model, one prompt, 16-token greedy generations.

## 37. Addendum 37 - p99 was step 0 all along, and the start-up transient gets its own knob (2026-11-30, round 40, local)

**Why this round is code, not a re-check.** Addendum 36's item 7 kept "`nff`'s p99 is still
not better" as an open negative. It is not a property of the split: with `-n 16` there are
fifteen decode samples, so `p99` *is* the largest of fifteen, and the largest one was always
decode step 0. `runner.cpp` has printed `DECODE_MS` since round 32; round 39's gate filter
dropped that line, so the samples sat in the host's `/tmp` for a round. Reading them
(`e3/state/r40-steps-A.txt`) answered the question without touching a machine:

```
ref w0   6.7 10.3  5.0 5.0 ... (flat)    nff w0   9.7 8.4  4.6 4.6 ... (flat)
moeshard 12.9 10.9 6.1 ... (flat)        refcpu   8.3 8.1  7.7 ... (flat)
```

**1. v15: `--warm-decode N`.** N decode-shaped passes run before the prompt, outside every
timed window: one token at position 0 on sequence 0, `llama_synchronize()` after each, then
`llama_memory_seq_rm(mem, 0, 0, 1)` drops the cell so the prompt rewrites `[0, n_p)` as if
nothing had run. Opt-in, default 0, prints `WARM_DECODE want= done= first_ms= total_ms=
token= seq_rm=`. It is `runner.cpp` only: no fork patch, so the tree stays at v14, both ends
rebuild `runner 987b57d1` (172,840 B) in 2-3 s with 0 warnings, and `libggml-hip` is
unchanged by the build on each end (A `85b76cd2` / 83,676,544 B, B `14f26248` / 83,676,296 B)
- Addendum 31's verdict is not disturbed by this round.

**2. The claim is a comparison, not an argument.** `ref` w0 vs w2 logits are byte-identical
(`c957eca747f7c90d`) and identical to round 39's single-machine reference file; ids
`48ed5e045be53d2f` and text `db7f535faf5883ab` in all eleven positive legs including the CPU
one; the negative control still diverges (`800dd82cc4188b83` / `cab95a059f730597`,
`RANKS_AGREE=0`); `seq_rm=1` everywhere; the ledger (2,261,379,072 B, 48 sharded tensors,
53.692% of the file held) and the 2439.2 MiB device footprint are unchanged.

**3. What the knob buys, and what it does not.** Three legs per arm, one binary (client side;
round 39's w0 medians in brackets for the same arms):

| arm | wd | prompt_ms | p50_ms | p99_ms | tok_s |
|:--|--:|--:|--:|--:|--:|
| `ref` GPU | 0 | 80.962 | 4.971 | 9.006 | 185.52 |
| `ref` GPU | 2 | 36.03 | 4.973 | 5.469 | 198.81 | (w0: 4.979 / 9.916 / 184.246) |
| `nff` | 0 | 84.853 | 4.641 | 9.669 | 186.09 |
| `nff` | 2 | 33.71 | 4.696 | 5.693 | 205.14 | (w0: 4.663 / 9.898 / 185.752) |
| `moeshard` | 2 | 35.769 | 6.433 | 7.767 | 153.27 |
| `nffneg` | 2 | 31.691 | 3.929 | 4.422 | 250.62 |

The steady state (median of steps 2-14) does not move: `ref` 5.00 ms/step at w0 and at w2. So
the whole `ref` difference is the transient, and **on equal footing `nff` is −0.277 ms p50
(−5.6%), +0.224 ms p99 (+4.1%) and +3.2% tok/s against the single machine** - the tail is
smaller than it looked but it is not gone. One pass is not enough: `ref` wd=1 keeps step 1 at
9.709 ms, because the decode shape is built again after the prompt evicts the cached graph
(three builds, see point 5).

**4. It is a measurement discipline, not a speed-up.** End to end for this 16-token
generation: `nff` w0 = 84.85 prompt + 80.61 decode = 165.5 ms, w2 = 72.24 warm + 33.71 prompt
+ 71.84 decode = 177.8 ms, i.e. **+12.3 ms (+7.4%) slower**. The warm passes do pay for
themselves in the prompt (84.85 → 33.71 ms, −60.3%; single machine 80.96 → 36.03, −55.4%; CPU
31.35 → 22.70), because the prompt graph's own first-execution cost is paid before the window
starts. Fixed overhead ≈ +20 ms against ≈ 0.65 ms saved per decode step puts the break-even
near `-n 32`. Below that, quote `PIPE` without the knob; the latch exists so both numbers can
be produced from one binary.

**5. Two instrument facts, both found by the gates failing to read what they expected.**
(a) `moe_load_split` counts *graph builds*: 2 shapes = 32 MoE-layer decisions normally, 48
with `--warm-decode` (decode built for the warm pass, prompt, decode again). The first matrix
expected 32 and printed `MOE_GATE=0` on an arm whose split was right (`0 + 48 == 48` held);
re-run with `EXPECT_LOAD=48` gives 1/1/1. **A warm-decode leg's `moe_layers` is 48, not 32.**
(b) `bash -s` over SSH: the gate's collect phase runs `ssh user@host-b "..."` without
redirecting stdin, so the inner ssh ate the outer script's remaining bytes and the first leg
matrix stopped silently after the first two-rank leg, exit 0. The harness now uploads the
script and runs `bash <file> </dev/null`.

**6. The mask's price, from a second direction.** Steady state gives `moeshard` 6.40 ms/step
against `ref` 5.00, i.e. `(6.40 - 5.00)/16 = 87.5 µs` per MoE layer, versus Addendum 36's
`(6.383 - 4.936)/16 = 90.4 µs` derived from medians. **Two independent 口径 agree within 3%**,
which is as far as this can be pushed without the `TP_NO_MASK` arm (still not run): the
number is solid, the mechanism ("two D2H/H2D round trips per layer") is still a hypothesis.

**7. Reading rule added.** A percentage over `-n 16` is a percentage over fifteen samples, and
the first two of them are start-up. From now on a decode timing is quoted either with
`--warm-decode 2` (steady state, and then the warm cost is stated) or with the step-0/step-1
samples named. Silent p99 over fifteen samples is how "the tail did not improve" was written
down in round 39 when the tail was the graph being built for the first time.

**8. Not established.** `nff`'s tail is reduced, not removed (5.693 vs 5.469 ms, worst step
5.7-6.1 against a 4.6 steady state); where those extra 1.0-1.4 ms come from is unknown, with
the same two candidates as before. The 87.5 µs/layer is still a difference of two arms.
`moeshard` is one leg. Round 39's route-check gap - the 75 prompt rows that only obey the
remap identity - is untouched. One model, one prompt, one machine pair.

## 38. Addendum 38 - the mask's price is per crossing, not per byte (2026-11-30, round 41, local)

**What was open.** Addendum 37 §6 and Addendum 36 §7 both leave the same sentence: the R4 v6
mask costs ~88 µs per MoE layer, two independent 口径 agree on the size, and the mechanism
("two CPU-hosted `ggml_map_custom1` ops per layer, hence two host round trips") is a
hypothesis. Two questions hide inside it - is the price **per op** (plumbing) or **per byte /
per compare** (8..128 ints), and are the two ops equally priced - and one arm answers neither.

**1. v16: the pair becomes selectable (`tools/runner/tp-r3/apply_tp.py`, `llama-graph.cpp`
only).** `TP_MASK_OPS` picks what the graph gets:

| value | graph | answer | safe? |
|:--|:--|:--|:--|
| `both` (default) | id remap + weight mask | correct | - |
| `ids` | remap only | foreign slots keep their router weight and read local expert 0: **wrong on purpose** | yes - the remap is what keeps every id in `[0, n_local)` |
| `maskidle` | both ops, the mask body writes `1` | **wrong on purpose**, same wrongness as `ids` | yes |

Each leg prints one `TP_MASK_MODE mode=… ops=… first_layer=…` line and `MASK_GATE` reads it
back: a silently defaulted patch would otherwise turn three arms into one arm measured three
times.

**2. The gate caught the patch's own bug, and the first matrix is kept.** The first build
compared the value as if `maskidle` were spelled `idle`, so the arm fell through to `both`:
`MASK_GATE=0 want=maskidle got=both`, `IDS_VS_REF=same (expect_wrong=1)`, `ARM_GATE=0
reason=no_change`. The fix is a stepwise upgrade of the parse inside `patch_v16_gc()` rather
than a marker-gated one, so a tree that already reports v16 still gets it (in place, 376 B,
`e3/state/r41-dryrun2.txt`); both ends rebuilt in 5 s with 0 warnings and the **whole matrix
re-run**, so every number below is one binary: `runner 987b57d1` (unchanged - no runner source
moved), `libllama 496ff35113578dc4` (6,079,768 B, identical on both ends), `libggml-hip`
unchanged by the build on each end (A `85b76cd2` / 83,676,544 B, B `14f26248` / 83,676,296 B) -
Addenda 28/31's verdict is not disturbed.

**3. Three legs per arm, `--warm-decode 2`, same prompt, greedy `-n 16`:**

| arm | p50 ms/token (median [min..max]) | p99 | tok/s | ids |
|:--|:--|--:|--:|:--|
| `ref` (1 box, ngl 99) | **4.976** [4.973..4.979] | 5.495 | 198.33 | `48ed5e045be53d2f` |
| `moeshard` / `both` | **6.390** [6.384..6.414] | 7.319 | 155.01 | `48ed5e045be53d2f` ✓ |
| `moeshard` / `ids` | **6.026** [5.904..6.043] | 6.552 | 166.34 | `01b9441f457b407a` |
| `moeshard` / `maskidle` | **6.326** [6.209..6.333] | 7.226 | 156.87 | `01b9441f457b407a` |

```
both     - ref    +1.414 ms/token  = +88.37 µs/layer     p99 +1.824 ms
ids      - both   -0.364 ms/token  = -22.75 µs/layer     (one op removed)
maskidle - both   -0.064 ms/token  =  -4.00 µs/layer     (same two ops, mask body = 1)
```

**4. Read.** (i) The mask's arithmetic is free: trivialising the body moves the median by 4 µs
in a 124 µs leg-to-leg spread, so ≥95% of the 88.37 survives without it. (ii) Removing one op
buys 22.75 µs/layer while its data is 512 B each way at `-n 16` - no byte rate explains that, a
per-crossing price does. (iii) The two ops are **not** equal: the remaining 65.6 µs/layer sits
with the remap, whose output feeds the expert GEMM, while the weight mask only has to be ready
by the slot multiply. (iv) So "per op" as a flat tax is wrong too: the price is per crossing
and per position in the graph. (v) Cross-check: the two independent routes to "masking removed"
- deleting the op and keeping it with a `1` body - give the **same ids**, so the knob does what
it claims. (vi) The CPU control from Addendum 32 still bounds the mechanism: the same two ops
in host memory cost nothing (`moeshard` 6.30 ms/token vs 7.96 for the single-machine CPU
reference), so this is the crossing, not the code.

**5. Gates.** 13/13 `LEDGER_GATE=1`; `MOE_GATE=1` and `MASK_GATE=1` on all 10 two-rank legs
(`MASK_GATE=0` on the three single-machine legs by design: the v6 block is never reached);
`RANKS_AGREE=1` / `RANK_LOGITS_BITWISE=1` on all 10; `REF_VS_CLI_BITWISE=0` on the `moeshard`
legs (the v4/v8 re-association, unchanged since round 22); ledger `2,261,379,072 B` held with
`1,950,351,360 B` sharded (53.692%), `weights_bytes_loaded=1,950,351,360`, 48 sharded tensors,
device 2439.2 MiB, VmRSS 413.4-413.6 MB - all unchanged from rounds 39/40. The instrumented leg
(`MOE_TRACE` + `TP_SHARD_DBG=all`) costs ~0.4-0.5 ms/token and is excluded from every median;
on it the route check still reads `ROUTE_READ_OK=273/273`, `REMAP_OK=348/348`, `verdict=1`, with
the same 75 prompt rows unjoined as in Addendum 36.

**6. Not done (kept).** The fix itself: dropping the mask op outright is worth 22.75 µs/layer
(0.36 ms/token, ~6% on this arm), and the two candidates are an all-zero sentinel expert
(`ne[2] = n_local + 1`, foreign ids redirect there) or an in-graph mask (`cast`+`sub`+`clamp`).
Neither was attempted: both change a mechanism that currently passes every gate. The 65.6
µs/layer of the remap is localised but not explained - the next experiment is a no-op `ids` arm
(identity remap, wrong answer) to separate that op's crossing from the GEMM waiting for it. The
route-check gap needs the ubatch `pos` inside a graph-time callback, i.e. a `llama-context.cpp`
hook plus a header field, not a one-liner. Only the GPU backend is covered. One model, one
prompt, one machine pair.

**Correction (2026-11-30, round 42).** Both candidates were built. The sentinel expert works and
returns 19.81 of the 22.75 µs/layer on an arm whose answer is intact; the in-graph mask buys
nothing (+4.75 µs/layer, inside the spread); and the arm proposed above to split the remaining
65.6 is unsound, because the ids also decide which expert pages the GEMMs read - a wrong-id
arm is dominated by that aliasing (-95.8 µs/layer) and cannot split anything. The best correct
arm is +21.64% above the single machine, so the speed line for this axis stops and its value is
capacity. See Addendum 39.

## 39. Addendum 39 - the mask op is gone both ways it could be built, and R4's speed line stops (2026-11-30, round 42, local)

Addendum 38 priced the v6 expert-shard mask as a pair of CPU-hosted custom ops: 88.37
µs/layer against the single-machine reference, 22.75 of which is one op and ~0 of which is
the compare. It left two ways to remove the op and one experiment to split what remained.
All three were built and run this round; one way works, one does not, the experiment is
unsound for a *measured* reason, and the verdict rule written into the state file before
the round was "within 5% = parity, above 10% = the speed line stops". It went above 10%.

**1. Two ways to drop a mask, and one control.** Both keep the id remap (which the GEMM
indexes with) and remove only the op that multiplies foreign slots by zero:

- `TP_MASK_OPS=sentinel` — the loader creates every expert tensor one expert wider and
  zeroes that expert (the bytes are not in the file: the read still takes exactly the half,
  and the extra expert is zeroed after the async uploads are synchronized). A foreign id is
  then *pointed at* the zero expert instead of multiplied away, so the remap - which already
  had to test the range - costs one branch more and nothing else. An mmap'd tensor is the
  file itself and cannot hold the extra expert, so the runner upgrades `--load-mode auto` to
  `none` on this arm and says so.
- `TP_MASK_OPS=ingraph` — the same 0/1 indicator as ggml nodes on the backend the ids
  already live on. The two thresholds cannot be `ggml_new_f32()` constants: llama.cpp builds
  graphs in a `no_alloc` context and that helper aborts
  (`ggml-cpu.c:769: GGML_ASSERT(!ggml_get_no_alloc(ctx)) failed`, both ranks, 0.9 s in), so
  they come from `ggml_arange`, which takes its values as op parameters and materialises
  them at execution: `step(id-base+0.5) - step(id-base-n+0.5)`. Nine nodes, no custom op.
- `TP_MASK_OPS=idsidle` — the remap op with a constant body: same node, same input, same
  output tensor, same dependency, no arithmetic. Answer wrong on purpose.

Identity, one binary pair: `runner 2a9431840bbd7a38` (172,888 B) and
`libllama e03da564c52ec897` (6,088,128 B) byte-identical on both ends, the three patched
sources too, and `libggml-hip` unchanged before and after the build on each end
(`85b76cd2` / `14f26248`) - i.e. Addendum 31's verdict is not disturbed.

**2. The matrix** (`--warm-decode 2`, greedy `-n 16`, GPU ngl 99, three legs per arm, client
`PIPE p50_ms`, median [min..max]):

| arm | p50 ms/token | p99 | tok/s | ids |
|:--|--:|--:|--:|:--|
| `ref` single machine | **4.968** [4.967..4.980] | 5.447 | 198.88 | `48ed5e045be53d2f` |
| `both` (control) | **6.360** [6.358..6.447] | 7.517 | 154.62 | correct |
| `sentinel` | **6.043** [5.938..6.104] | 6.966 | 163.66 | correct |
| `ingraph` | **6.436** [6.383..6.493] | 7.899 | 153.72 | correct |
| `idsidle` | 4.827 [4.823..4.913] | 6.107 | 198.68 | wrong, by design |

```
both     - ref      +1.392 ms/token = +87.00 µs/layer   (Addendum 38: +88.37, -1.5%)
sentinel - both     -0.317 ms/token = -19.81 µs/layer   ids intact, ranges disjoint
sentinel - ref      +1.075 ms/token = +67.19 µs/layer   (Addendum 38's `ids`: 65.6)
ingraph  - both     +0.076 ms/token =  +4.75 µs/layer   inside the spread, i.e. nothing
idsidle  - both     -1.533 ms/token = -95.81 µs/layer   not the op, see §4
```

**3. The two accounts close.** Removable 22.75 + irreducible 64.25 = 87.00 µs/layer, and
87.00 is this round's independent re-measurement of `both - ref`. So the pair's price is now
accounted for twice, from two different arms (Addendum 38's deliberately-wrong `ids` arm and
this round's *correct* sentinel arm), and the correct arm returns 87% of the removable piece.
That is the first time on this line that removing one link of the mechanism leaves the answer
intact *and* the wall clock better: p99 7.517 -> 6.966, tok/s 154.6 -> 163.7 (+5.9%).

**4. `ingraph` is a negative result, and `idsidle` is a broken experiment - both kept.**
Replacing the crossing with nine GPU nodes costs about what the crossing cost (+4.75
µs/layer, p99 +0.38 ms): "no host round trip" is not the same as "free". And the arm meant to
split the remaining 65.6 cannot split it: with every slot pointing at expert 0, a layer's
eight expert GEMMs read *one* weight matrix instead of eight (that they are memory-bound at
batch 1 is the inference, not instrumented this round), so `idsidle` is 1.53 ms/token faster
than `both` and faster than the single machine. -95.8 µs/layer is the price of the distinct expert set, larger than the quantity
being split; **any** arm that changes the ids is dominated by that aliasing, which is also
why Addendum 38's proposed identity arm could not have worked (it is additionally an
out-of-bounds read). The 65.6 stays localised to the remap op that feeds the GEMM, with its
mechanism unexplained, and now known not to be removable by changing what that op computes.

**5. Verdict: the expert-dim shard is a capacity mechanism, and the ADR says so.** Best
correct arm 6.043 vs 4.968 is **+21.64%**, against a 10% stop threshold; reaching parity
(<=5%) would need another **-51.66 µs/layer**, 2.6x the size of the piece that four rounds of
work removed. Per the rule written before the round, **the speed line for R4's expert-dim
shard stops here.**

So the dual-machine value in this ADR is rewritten for that axis: **it is not "faster", it is
"it holds a bigger model"**. The numbers, from this round's ledger rather than from RSS:

| | `both` / `ingraph` | `sentinel` | single machine |
|:--|--:|--:|--:|
| tensor bytes held per rank | 2,261,379,072 | 2,322,327,552 | 4,211,730,432 |
| share of the 4,211,730,432-byte file | **53.692%** | **55.140%** | 100.000% |
| device memory after load | **2439.2 MiB** | **2497.2 MiB** | 4299.2 MiB |
| VmRSS after load | 413.1-413.5 MB | 413.2-413.3 MB | 409.5 MB |

53.692% = 311,027,712 B of non-expert weights (duplicated) + 1,950,351,360 B of expert halves;
the sentinel's extra 60,948,480 B is exactly one expert per sharded tensor (16 layers x 3
matrices, i.e. 1/32 of the halves), and the device footprint moves by 58.0 MiB - the same
quantity in the other unit. So candidate (a) buys 0.32 ms/token with 58 MiB of resident
weight per rank: a trade, printed rather than argued.

This is about the expert-dim axis (`moeshard`). The load-time n_ff half (`nff`) keeps its own
record from Addenda 35/36 - 4.646 [4.639..4.657] vs 4.979 [4.976..4.983], -6.67% with
disjoint ranges, same 53.692% and the same 2439.2 MiB - and it was **not** re-measured this
round; quote it with its round. The honest sentence is therefore narrower than "the second
machine does not help": the arm that shards experts is a capacity arm, the arm that halves
n_ff is a small speed arm *and* a capacity arm.

**6. Gates.** 15/15 gate files: `LEDGER_GATE=1` on all (three ledger shapes, each three
times); `MOE_GATE=1` 12/12 (`moe_sliced=48 moe_load_split=0 moe_layers=48` - `--warm-decode`
builds three graphs, Addendum 37 §5); `MASK_GATE=1` 12/12 TP legs (the three single-machine
legs print 0 because `grep -c` exits 1 on zero matches and the shell wrapper then yields
`0\n0` - a wart inherited from Addendum 38, read as "no mask line on the single machine",
which is the expected state); `SENTINEL_GATE=1` 3/3 (`widened=48 forced=1 zeroed_lines=1`);
`INGRAPH_GATE=1` 3/3 (`gops=9`); `ARM_GATE=1` 15/15; `RANKS_AGREE=1` and
`RANK_LOGITS_BITWISE=1` 12/12; zero error lines in all 30 collected logs. Evidence:
`e3/artifacts/r42-gates.md`, `e3/state/r42-legs/`, `r42-timing.txt`.

**7. Not done (kept).** The 65.6's mechanism; the route-check's 75 prompt rows (Addendum
36's gap); a same-round `nff` vs `moeshard` comparison; the mixed `ngl` ladder; and coverage
beyond one GPU backend, one model, one prompt and one machine pair.

## 40. Addendum 40 - the two shard axes do not compose on two ranks, so 53.692% is a floor (2026-11-30, round 43, local)

Addendum 39 rewrote R4's expert-dim shard as a capacity mechanism and wrote the numbers it
buys: 53.692% of the 4,211,730,432-byte file per rank (55.140% with the zero sentinel),
2439.2 MiB of device, VmRSS 413 MB. A capacity claim that stops at one fraction invites the
next question, so this round asked it: **do the two load-time shard axes compose?** `nff`
(mode 2, every expert at `n_ff/2`) and `moeshard` (mode 1, half the experts at full width)
both existed. Asking for both used to run mode 2 and **drop the expert request** — the
runner derived the mode as `nff ? 2 : experts` — so the pair was never an arm, only a
command line that looked like one.

**1. What was built (v18).** Mode 3: `--tp-shard-experts 1 --tp-shard-nff 1` now loads each
rank's run of experts, each cut to `n_ff/2`, and the runner prints `TP_SHARD mode=3` so the
arm is visible on every leg (the gate reads that line back; a silent fallback to mode 2 is
the failure being removed). Loader: `tp_shard::expert_lo`, the n_ff assembler walking
`n_local` experts from `expert_lo`, `ne[2]` reduced on the n_ff metadata path, the zero
expert priced at one *reduced* expert, and a `throw` for a tensor that cannot be cut on both
axes (loading it whole would feed a local-expert graph a full matrix and the AllReduce would
add both ranks' full contributions - a plausible wrong answer). Graph: three lines (global
axis 3; `tp_pre` accepts `axis >= 2`; the v4 view is off for both load-time halves). v18 is
also the first patch applied **to an already-patched tree**, so the applier gained an entry
point that detects the v17 marker and runs v18 alone; the build log prints which one ran.

Identity, one binary pair: `runner 4cfee5bf18ecdfd3` (172,888 B), `libllama 6be6316cf8c2e470`
(6,088,128 B), three sources byte-identical on both ends, `include/llama.h` unchanged, and
`libggml-hip` untouched by the build on each end (`85b76cd2` / `14f26248`) - Addendum 31's
verdict not disturbed.

**2. The matrix** (3 legs per arm, `--warm-decode 2`, greedy `-n 16`, GPU ngl 99, client
`PIPE p50_ms`, median [min..max]):

| arm | p50 ms/token | p99 | tok/s | answer |
|:--|--:|--:|--:|:--|
| `ref` single machine | **4.976** [4.971..4.979] | 5.462 | 198.70 | yardstick |
| `nff` (mode 2) | **4.637** [4.637..4.656] | 5.765 | 209.16 | correct |
| `moeshard`+`sentinel` (mode 1) | **6.020** [6.007..6.150] | 7.065 | 164.08 | correct |
| `twoaxis`+`sentinel` (mode 3) | 4.804 [4.778..4.813] | 5.818 | 202.03 | **unsound** |
| `twoaxneg` (mode 3, no collective) | 4.071 [4.066..4.087] | 5.150 | 239.55 | wrong by design |
| `nffneg` (mode 2, no collective) | 3.919 [3.917..3.925] | 4.407 | 251.26 | wrong by design |

Two gaps in Addendum 39 close as a side effect, both measured in the same hour: the
same-round `nff` vs `moeshard` comparison (4.637 vs 6.020 - the n_ff half is **1.383
ms/token faster** while holding *less*, 53.692% vs 55.140%, because every expert is present
so no id is ever foreign and no mask or sentinel is needed), and `moeshard` at **+20.98%**
against the single machine, re-confirming Addendum 39's +21.64% across a second round and a
second build. The speed line stays stopped; nothing here re-opens it.

**3. Mode 3 cannot be correct on two ranks, and the reason is arithmetic.** With n_ff cut in
two, one expert's FFN is `down_e[0:n/2]·act(up_e[0:n/2]·x) + down_e[n/2:n]·act(up_e[n/2:n]·x)`:
**both** halves of the *same* expert must be summed. Expert sharding puts expert `e`'s whole
n_ff on one rank, so cutting both axes leaves that rank holding `(e, half 0)` and **nobody**
holding `(e, half 1)` - the peer's slot for `e` is a foreign id, i.e. the zero sentinel. The
sum over ranks is missing one half of every *local* expert's FFN. To have each rank hold a
quarter, every expert's two halves would have to sit on different ranks, which forces both
ranks to hold *all* experts - that is mode 2, not a composition. **Four ranks (2 experts × 2
n_ff) make it work; that is a machine-count question, not a knob in this code.**

Measured and consistent with that arithmetic: logits `rel` vs the reference is 1.871e-02
(`nff`) and 2.263e-02 (`moeshard`) - the re-association class every correct TP arm has - and
9.870e-01 (`nffneg`, one n_ff half of every expert, unsummed), **1.070e+00 (`twoaxis`)**, and
1.126e+00 (`twoaxneg`, both defects). The defect class "drop one n_ff half" lands at
`rel ≈ 1.0` in two independent arms; mode 3 sits in it. Both ranks of the mode-3 arm agree
**bit for bit** (`RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, three legs), i.e. the collective
and the id remap work - what is missing is a tensor nobody holds. Not discriminated: a loader
offset bug in the `expert_lo` path (exercised only by mode 3) would produce a similar
signature; the cheap closure, if a later round needs the arm *proved* rather than *reasoned*,
is a byte-level compare of one assembled tensor against its file ranges.

**4. The capacity number, and why 53.692% is a floor.** Ledger, identical within each arm
over three legs (`bytes_all` = every tensor this rank holds, over the 4,211,730,432-byte
file):

| | `ref` | `nff` | `moeshard`+`sentinel` | `twoaxis` |
|:--|--:|--:|--:|--:|
| bytes held per rank | 4,211,730,432 | 2,261,379,072 | 2,322,327,552 | 1,316,677,632 |
| share of the file | 100.000% | **53.692%** | **55.140%** | 31.262% |
| device after load | 4299.2 MiB | **2439.2 MiB** | **2497.2 MiB** | 1539.2 MiB |
| VmRSS after load | 399.8 MB | 405.2 MB | 403.5-403.9 MB | 405.1 MB |

The sentinel's extra expert is still exactly 60,948,480 B (1/32 of the halves) and 58.0 MiB
of device, and on the two-axis arm one **reduced** expert is 30,474,240 B - half that unit,
which is what the composed shard should cost. Extrapolating each arm's measured MiB-per-held-
GB to the single-machine per-rank budget of 4299.2 MiB (arithmetic, not a measurement):

| arm | MiB per held GB | file that fits per rank | × the 4.21 GB model |
|:--|--:|--:|--:|
| `ref` | 1020.8 | 4.21 GB | 1.00× |
| `nff` | 1078.6 | **7.42 GB** | **1.76×** |
| `moeshard` | 1075.3 | 7.25 GB | 1.72× |
| `twoaxis` (unusable) | 1169.0 | 11.76 GB | 2.79× |

So the honest capacity sentence for this pair is: **two ranks hold 53.692-55.140% of the
file, which at today's per-rank device budget means a ~7.3 GB file - 1.7× what a single
machine holds.** The 31.262% footprint exists and is measured, but it belongs to an arm that
cannot compute the model, which is exactly what makes 53.692% a floor rather than a choice:
two axes need four ranks, and until the pair grows the ceiling stays at 53.692% (or 55.140%
if the zero sentinel is used) with `nff` as the axis to prefer - it holds less and is faster.

**5. Gates.** 18/18 gate files: `LEDGER_GATE=1` on all (three ledger shapes, three legs
each, plan == observed and split identity on every leg); `MASK_GATE=1` 18/18 - including the
single-machine legs, which now read `want=both got=none mode_lines=0` with a `1` instead of
the `0`/`0\n0` wart Addenda 38/39 carried, so that fix is confirmed on a real matrix;
`MOE_GATE=1` 12/12 on the loader-sharded arms (the three `twoaxneg` legs read `moe_sliced=48`
because with the collective off the graph takes the unsliced path - right counter, control
arm); `SENTINEL_GATE=1` 9/9 (`widened=48 forced=1 zeroed_lines=1 mode=sentinel`, now
accepting either load-mode-upgrade spelling and still requiring one); `TWOAXIS_GATE=1` 6/6
(`mode=3 shard_axis=3 nff_shard=1` on both ranks); `ARM_GATE=1` 15/15 (9 same, 3 wrong by
design, 3 unsound-as-expected); `RANKS_AGREE` and `RANK_LOGITS_BITWISE` 1 on all nine
sound/mode-3 legs and 0 on the six no-collective controls, which is what those controls are
for; zero error lines in all 36 collected logs. Evidence: `e3/artifacts/r43-gates.md`,
`e3/state/r43-legs/`, `r43-timing.txt`, `r43-smoke*.txt`, `r43-dryrun.txt`.

**6. Not done (kept).** The 65.6 µs/layer mechanism (Addendum 39); the route-check's 75
prompt rows (Addendum 36); a byte-level proof that the mode-3 loader read the right experts
(§3); the mixed `ngl` ladder; and coverage beyond one GPU backend, one model, one prompt and
one machine pair. The four-rank composition this addendum's arithmetic calls for is not
available with two machines and is not attempted here.

## 41. Addendum 41 - the route check covers every row, because two mechanisms were wrong (2026-11-30, round 44, local)

Addendum 36 turned the router dump into a check and declared one gap: a prompt ubatch of more
than one token could not be joined to `MOE_TRACE`. Row 0 matched, rows 1..4 did not, so 75 of
316 rows were covered only by the remap identity; Addendum 38 re-measured 348 rows with the
same 75 uncovered and proposed printing the ubatch position. This round printed it and the gap
turned out to be **two** things, only one of which was the row-index join key.

**1. What was wrong.** `TP_SHARD_DBG` named a row by its index inside the ubatch while
`MOE_TRACE` is keyed by `token_pos`. That is the documented half. The other half is in the
trace reader: `llama_moe_trace::attach()` captures the router ids tensor *before* the v6 remap,
and that tensor is `ggml_argsort_top_k()`'s output - a `ggml_view_4d` of the full argsort
result, where one token's `n_expert_used` slots are 4 bytes apart and two tokens are
`n_expert*4` apart. The read-back used `ggml_backend_tensor_get(t, buf, 0, n*sizeof)` in one
call, which copies the tensor's memory **contiguously** and has no notion of `nb[]`. So rows
>= 1 of a multi-token ubatch were read out of the middle of token 0's argsort row. Row 0 was
right, every single-token ubatch was right, and that is exactly the signature Addenda 36/38
recorded as "the row index is not a valid join key".

The measurement that separated the two: the first v19 leg printed `tok=` and the prompt rows
0 joined while 1..4 did not, *and* the last layer - the one cropped to the output rows by
`ggml_get_rows(cur, inp_out_ids)`, so a single row - joined. A wrong `tok` column cannot
explain that pattern; a contiguous read of a strided view does.

**2. What was built (v19), four files, no arithmetic.** `include/llama.h` declares
`llama_tp_ubatch_pos()`; `src/llama-graph.cpp` holds the per-execution position vectors and the
dump gains `sent=`, `n_pos=`, `n_row=` and a per-row `tok=`; `src/llama-context.cpp` calls the
setter immediately before `graph_compute()`; `src/llama-moe-trace.h` copies the ids and weights
row by row at the tensor's own stride (`ne[2] > 1 ? nb[2] : nb[1]`). The dump's `sent=` column
is not cosmetic: without it the checker cannot tell a `both` arm's zero from the sentinel arm's
`n_local`, and it reported 347 of 348 rows as bad remaps on the first sentinel leg it saw.

Positions are taken **per execution, not per graph build**, and that is the round's first kept
failure. The first v19 put them on the mask object, which `build_moe_ffn` creates once per
graph; `llama_context::process_ubatch` reuses the previous graph whenever
`res->can_reuse(gparams)`, so the mask outlives its ubatch. Measured on that build: the two
warm-up decode steps joined 16/16 layers, the prompt 15/76, and **every decode step after the
prompt 0/16** - all printing `tok=0`, the first ubatch's position. A build-time snapshot of
per-ubatch data is wrong for the same reason a cached graph is fast.

**3. The result.** Two instrumented legs (same binary, `MOE_TRACE` + `TP_SHARD_DBG=all`,
`--warm-decode 2`, greedy `-n 16`, `moeshard`+`sentinel`):

```
ROUTE_CHECK tp_dump_lines=288 tp_dump_rows=348 tp_steps=18 tp_layers=288 JOIN=pos
  rows_with_tok=348 rows_tok_neg1=0 multi_row_keys=15 rows_in_multi_row_keys=75
  trace_records=348 joined=348 ROUTE_READ_OK=348 ROUTE_READ_BAD=0
  REMAP_OK=348 REMAP_BAD=0 uncovered_rows=0 own_slots=1352 foreign_slots=1432 verdict=1
```

Both legs identical digit for digit. Coverage is 348/348 (Addenda 36/38: 241/316 and 273/348),
the 75 prompt rows are joined rather than merely remap-checked, `uncovered_rows=0`, and the
`nff` control - which keeps every expert, builds no mask and therefore dumps nothing - reports
`tp_dump_rows=0 verdict=0` (its `POS_GATE=0 reason=no_dump_lines` says why). A check with
nothing to join is not a pass, and the control cannot pass by accident.

**4. Identity and the matrix.** `runner 4cfee5bf18ecdfd3` (172,888 B, **unchanged** - v19 does
not touch the runner), `libllama b35aec74f4a6591c` (6,088,328 B) byte-identical on both ends,
`llama-graph.cpp b73d7288`, `include/llama.h b94f5023`, `src/llama-model-loader.cpp` unchanged
at `0561fab9`, and `libggml-hip` untouched by the build on each end (`85b76cd2` / `14f26248`) -
Addendum 31's verdict not disturbed.

Nine legs, six of them timing legs (3 per arm), three instrumented and excluded from every
median:

| arm | p50 ms/token | p99 | tok/s | ids |
|:--|--:|--:|--:|:--|
| `ref` single machine ngl 99 | **4.975** [4.969..4.976] | 5.488 | 198.60 | `48ed5e045be53d2f` |
| `moeshard` + `sentinel` | **6.076** [5.989..6.118] | 6.816 | 161.46 | `48ed5e045be53d2f` |
| `moeshard` + `sentinel` + dump (2 legs) | 6.581 / 6.531 | 7.837 / 7.578 | 151.1 / 152.7 | `48ed5e045be53d2f` |
| `nff` + dump (1 leg, control) | 5.434 | 6.449 | 179.97 | `48ed5e045be53d2f` |

`moeshard - ref` = **+1.101 ms/token = +68.81 µs/layer (+22.13%)**, p99 +1.328 ms. Steady
column (`DECODE_MS`, step 2..14): 5.00 vs 5.90-6.10 ms/step. Ledger per leg unchanged:
`moeshard` holds 2,322,327,552 B = 55.140% of the file (sentinel included) and 2497.2 MiB of
device, `nff` 2,261,379,072 B = 53.692% and 2439.2 MiB, `ref` 100.000% and 4299.2 MiB; VmRSS
409.1-414.9 MB.

**5. Verdict: the speed line stays stopped, and this round is the third measurement of it.**
The criterion in the state file is "<=5% is parity, >10% stops the line". +22.13% against
Addenda 39's +21.64% and 40's +20.98% - three rounds, three builds, one verdict
(`V14_VERDICT=STOP_SPEED_LINE`). Nothing in this round re-opens it: the only change is
accounting, and both ranks still answer `48ed5e045be53d2f` and agree bit for bit. Addendum 40's
capacity sentence is unchanged and remains the value of this pair: **two ranks hold
53.692-55.140% of the file, ~7.3 GB per rank, 1.7x a single machine**, with `nff` the axis to
prefer.

**6. One corpus caveat, written down because it changes how old traces may be read.** Every
`MOE_TRACE` record produced before v19 from a ubatch with more than one token has rows >= 1
read from the wrong offsets. No gate in Addenda 15-40 depends on those rows (the correctness
gates are ids/logits; the retention study G3-G6 ran decode steps), but a future reader
comparing a pre-v19 trace to a post-v19 one should expect the prompt rows to differ, and the
format itself did not change.

**7. Not done (kept).** The 65.6 µs/layer mechanism (Addendum 39) - the position of the remap op
is now instrumentable but was not moved; the four-rank composition (Addendum 40); a byte-level
proof that the mode-3 loader reads the right experts; the mixed `ngl` ladder; and coverage
beyond one GPU backend, one model, one prompt and one machine pair.

## 42. Addendum 42 - an op nothing reads is free, so the 65.6 µs/layer was never the crossing (2026-12-01, round 45, local)

Addendum 39 priced the mask pair at +88.37 µs/layer and left one question open: of the
65.6 µs/layer that "follows the op the GEMM indexes with", how much is *one op crossing the
host boundary* and how much is *the GEMM waiting for it*? Addendum 40 answered a different
question better - it stopped the speed line and turned the expert shard into a capacity
statement - and left that split untouched. Addendum 41's proposal for it (an identity-ids arm)
was dead on arrival: Addendum 40 measured why, namely that any arm changing the ids is
dominated by the distinct-expert working set (−95.8 µs/layer of aliasing when every slot
points at expert 0, larger than the thing to be measured).

**1. The method: price an op by adding one nobody reads.** v20 adds three arms that change
nothing the remap op computes, so the answer stays `48ed5e045be53d2f`:

* `xop` / `xop3` - the remap op *again*, same input, same body, expanded into the graph with
  `ggml_build_forward_expand` and read by nothing (once and three times). ggml executes every
  node in the graph, and the callback's one-shot line `TP_MASK_XOP ran=1` is in every such leg,
  so this measures a price, not a dropped node. The extra op uses a body-identical callback
  *without* the R39 dump, so the route check's counts cannot move with the arm.
* `order` - the same two ops, same bodies, same ids, with the ids op put into the graph before
  the mask chain (`TP_MASK_ORDER ids_node=41 own_node=45` on all 48 layer-builds of every leg).
  This is the one knob that can move "the GEMM waits" without touching what the GEMM reads.

**2. The numbers (39 legs, 8 arms, one binary pair, no instrumented legs).** Client
`PIPE p50_ms` per token, median `[min..max]`; `µs/layer` = ms/token × 1000 / 16:

| arm | n | p50 ms/token | ids |
|:--|--:|--:|:--|
| `ref` single machine | 3 | **4.973** [4.970..4.974] | `48ed5e045be53d2f` |
| `both` (two ops, Addendum 39's control) | 6 | **6.344** [6.169..6.427] | ✓ |
| `sentinel` (one op) | 6 | **5.971** [5.898..6.103] | ✓ |
| `xop` (one unconsumed op) | 6 | **6.020** [5.943..6.124] | ✓ |
| `xop3` (three unconsumed ops) | 6 | **6.011** [5.964..6.046] | ✓ |
| `order` (two ops, ids first) | 6 | **6.216** [6.103..6.321] | ✓ |
| `ingraph` (nine ggml nodes) | 3 | 6.452 [6.408..6.460] | ✓ |
| `ids` (weights unmasked) | 3 | 5.899 [5.839..5.942] | `01b9441f457b407a` (wrong by design) |

Exact permutation on the mean, all relabellings of the pooled legs: `sentinel − both`
p=0.0022, `order − both` p=0.0476, `xop − sentinel` **p=0.43**, `xop3 − sentinel` **p=0.44**,
`ingraph − both` p=0.071, `both − ref` and `sentinel − ref` p=0.0119. Three legs per arm did
not separate the two small prices; five arms were extended to n=6 before anything was claimed,
and that extension is what turned `order` from "inside the spread" into a separable −8.00
µs/layer while leaving the per-op price inseparable from zero.

**3. The split, and the answer.** An op nothing waits for costs **≤3.06 µs/layer**
(`xop − sentinel` +0.049 ms/token) and its three-op slope **+0.84 µs/layer** is the same
reading within 2.2 µs/layer. So of the 62.38 µs/layer this round measures for
`sentinel − ref`, at most ~5% is one crossing; the other ~59 is the shard itself (half the
experts resident per rank, the router ids and weights travelling to where the GEMM reads them,
different GEMM shapes) and is not a per-op price at all. What does cost is being on the
**consumed** path: removing the mask op is worth **−23.28 µs/layer** (p=0.0022), it still pays
exactly the sentinel bytes (2,322,327,552 B - an op is not a byte, which is what lets it be
priced), and of that 23.28 exactly **−8.00** is dispatch order (`order − both`, p=0.0476),
leaving ≈15 for the op's own round trip on a path whose result is read.

Two readings die here, deliberately: "the 65.6 is the host crossing" (one unconsumed crossing
is free within resolution, and the in-graph arm that removes the crossing entirely is +6.78 -
its replacement costs more than what it removes), and "an identity-ids arm could have measured
it" (Addendum 40's aliasing; the way to price an op without changing an answer is to add one
nobody reads).

**4. One failure worth keeping.** The first v20 made both GPUs fault. The MoE shape check asked
the enum (`llama_tp_mask_mode() == SENTINEL ? 1 : 0`) while the loader asked
`llama_tp_shard_sentinel()`, which v20 widened for the new arms: tensors 33 experts wide, check
expecting 32, every MoE layer logged `expert shard shape mismatch … layer left whole` (no mask
line: `MASK_GATE=0 mode_lines=0`), the GEMMs then indexed a 33-wide tensor with global ids
0..63, and both ranks died in `quantize_mmq_q8_1 … HSA_STATUS_ERROR_MEMORY_FAULT`
(`CLI_RC=143`, `GPU HANG ANALYSIS` on both queues). The loader's question is now the single
source of truth. The tree was reverted to v19 (`b73d7288` on both ends, checked) and
re-patched; the first build (`libllama 4be97a9c`) and its smoke leg are on record and are in no
median. Both hung processes were killed by PID.

**5. Identity.** `runner 7bcee8fc43cfe7dc` (172,888 B; changed by one printf - the sentinel
load-mode line now names the env value that forced it, so an `xop` leg cannot print
`TP_MASK_OPS=sentinel`), `libllama ebd6ad7e615d51d8` (6,092,696 B) byte-identical on both ends,
`llama-graph.cpp fb4a6b00`, `src/llama-model-loader.cpp 0561fab9` and `include/llama.h
b94f5023` **unchanged**, `libggml-hip` and `libggml-cpu` unchanged by the build on each end
(`85b76cd2`/`14f26248`, `bcabc6d9`) - Addendum 31's verdict not disturbed. `BUILD_RC=0`,
errors 0, warnings 0.

**6. Verdict: the speed line stays stopped, for the fourth time.** Best correct arm `sentinel`
5.971 vs `ref` 4.973 = **+20.07%**; `xop` +21.05%, `xop3` +20.88%, `order` +24.98%. Parity
needs another **−46.83 µs/layer**, which is twice what removing one op in five rounds has
bought (23.28), and §3 says that money is not in the ops. Same line, four binaries: +21.64
(Addendum 39), +20.98 (40), +22.13 (41), +20.07 (this one). `V14_VERDICT=STOP_SPEED_LINE`.

The value of this pair is therefore **capacity, not speed**, and the ledger says it in the same
breath: two ranks hold 53.692-55.140% of the file each (2,261,379,072 / 2,322,327,552 B of
4,211,730,432), 2439.2-2497.2 MiB of device against 4299.2 MiB, about 7.3 GB per rank and 1.7×
a single machine - enough to hold a model a single 395 cannot, with `nff` the axis to prefer
(Addendum 40). A reader who wants the one-line version: **the dual machine is not faster; it is
bigger.**

**7. Not done (kept).** The ~59 µs/layer of non-op cost inside the shard (mechanism untouched;
this round only bounds the op part); the four-rank composition (Addendum 40); a byte-level
proof that the mode-3 loader reads the right experts; the mixed `ngl` ladder and any
capacity-arm long generation; and coverage beyond one GPU backend, one model, one prompt and
one machine pair.

## 43. Addendum 43 - the last crossing is worth nothing, and the residual is the accelerator (2026-12-01, round 46, local)

Addendum 42 closed the "how much is a crossing" question for an op *nobody reads* (≤3.06
µs/layer) and left the consumed path open: it read the ≈15 µs/layer remainder of the mask op's
price as "the op's own round trip on a path whose result is read". That reading needed one arm
that had never been built - the crossing removed while everything else stays fixed. Addenda 39
and 42 each moved two things at once (`ingraph` replaced the mask op with nine nodes *and* added
a multiply on the weights tensor; `xop`/`xop3` priced an unconsumed op).

**1. The arm.** `ggml_map_custom1` is claimed by `ggml-cpu.c` alone, so with `--ngl 99` every
`sentinel` layer routes the router ids down to the host and back before the expert GEMM can be
dispatched. `sgraph` (v21) makes exactly the sentinel's decision with nine ggml nodes the
accelerator does claim:

```
x    = scale_bias(cast(ids, f32), 1, -base)   ids are integers, so x is integer-valued
p    = clamp(x, 0, nl)                        in range: x   below: 0   above: nl
neg  = -clamp(x, -1, 0)                       1 exactly when x <= -1
ids' = cast(p + (nl - p) * neg, i32)          below: nl     in range: x above: nl
```

The constants are the trap and are avoided: `ggml_new_f32()` aborts in a `no_alloc` graph
(Addendum 39's first in-graph leg) and `ggml_arange` builds a *tensor* that has to be
materialised somewhere, while `ggml_scale_bias` and `ggml_clamp` take their values as op
parameters. Backend claims were read before the arm was written (`GGML_OP_CPY` - which is what
`ggml_cast` builds, there is no `GGML_OP_CAST` - plus `SCALE`, `CLAMP`, `SUB`, `MUL`, `ADD` are
all in `ggml-cuda.cu`; `MAP_CUSTOM1` is not).

**2. The number: +0.84 µs/layer, p=0.42.** 44 legs, 8 arms, one binary pair, two backends
(`--ngl 99` and `--ngl 0`), `-n 16` greedy; client `PIPE p50_ms` per token, median `[min..max]`,
`µs/layer` = ms/token × 1000 / 16:

| arm | n | p50 ms/token | ids |
|:--|--:|--:|:--|
| `ref` single machine, HIP | 3 | **4.970** [4.969..4.973] | `48ed5e045be53d2f` |
| `both` (two custom ops) | 6 | **6.374** [6.204..6.530] | ✓ |
| `sentinel` (one custom op) | 6 | **5.951** [5.928..5.985] | ✓ |
| `sgraph` (zero custom ops) | 6 | **5.965** [5.920..6.062] | ✓ |
| `ids` (weights unmasked) | 3 | 5.915 [5.888..6.037] | `01b9441f457b407a` (wrong by design) |
| `refcpu` single machine, CPU | 6 | **7.662** [7.509..7.688] | ✓ |
| `sentinel@cpu` | 6 | **7.163** [7.113..7.426] | ✓ |
| `sgraph@cpu` | 6 | **7.354** [7.208..7.592] | ✓ |

`sgraph − sentinel` = **+0.013 ms/token = +0.84 µs/layer, p=0.4177 (n=6/6): not separable from
zero.** The arm answers with the same ids on both ranks, holds *exactly* the sentinel's bytes
(2,322,327,552 B / 55.140% / 2497.2 MiB), and its instrumented leg prints `mode=sgraph ops=0
gops=9` with **no** router dump while `sentinel`'s prints `ops=1` with two - the node that made
the ids was built by the graph, not by a vertex callback.

So Addendum 42's ≈15 does not survive as "the op's round trip": a crossing removed outright buys
zero. The three readings now agree - an unread op ≤3.06 (Addendum 42), a read op on the ids path
+0.84 (this one), and removing the mask op *plus* its multiply on the weights −26.44 (this one,
p=0.0022; records −23.28/-22.75/-19.81). What the mask op costs is not that it crosses, it is
what `both` does besides crossing: the `ggml_mul(weights, own)` node that rewrites the tensor the
expert GEMM consumes. That mechanism is named here and **not** measured.

**3. The residual is the accelerator, not the shard.** Same binary, same model, same prompt, same
shard, same wire, `--ngl 0`:

```
sentinel@cpu - refcpu      -31.19 µs/layer   p=0.0022  (-6.51%)   the shard is FASTER on CPU
sgraph@cpu   - refcpu      -19.25           p=0.0065  (-4.02%)
sgraph@cpu   - sentinel@cpu +11.94          p=0.0584  (+2.67%)   the nine nodes are not free
sentinel     - ref         +61.31  µs/layer  (GPU, same night)   spread across backends: 92.50
```

The wire, the collective count, the routing and the arithmetic are identical in both blocks, so
the +61 µs/layer cannot be the shard's wire or its arithmetic: it is what the accelerator path
pays for the shard's *shape* - 33-wide expert tensors of which eight are used, halved GEMMs, and
the extra nodes a foreign id needs. A CPU profits from halving the work; a 395's GPU is not
compute-bound, so the shape change is pure loss. This is why five rounds of removing ops could
not approach parity, and it makes the stop structural rather than incremental: parity would need
a different expert-GEMM shape (`nff`, Addendum 40's axis), not another arm.

**4. Identity.** `runner 7bcee8fc43cfe7dc` (172,888 B) **unchanged from Addendum 42** - rebuilt
from unchanged source and came out byte-identical, which is the check that this round edited no
runner source. `libllama 52f15743db5bfba9` (6,092,696 B) byte-identical on both ends,
`llama-graph.cpp f6879a60` (+2035 B), `llama-model-loader.cpp 0561fab9` and `include/llama.h
b94f5023` **unchanged** (the loader already answered this question), `libggml-hip`/`libggml-cpu`
unchanged by the build on each end (`85b76cd2`/`14f26248`, `bcabc6d9`). `BUILD_RC=0`, errors 0,
warnings 0. Local dry-run against the deployed v20 bytes: 6/6 anchors once each, idempotent,
`+2039` B, no v19 dump line, no position global, no shape check, no v20 extra-op node touched.

**5. Gates.** 44/44 `LEDGER_GATE`, 44/44 `MASK_GATE`, 35/35 `MOE_GATE`, 26/26 `SENTINEL_GATE`
(`forced_by` = the arm's own env value), **13/13 `SGRAPH_GATE`** (`custom_ops=0`, `gops=9`,
`xop_ran=0`, and `ids_cb_lines=0` on the instrumented leg), 35/35 `RANKS_AGREE` and
`RANK_LOGITS_BITWISE`, ids `48ed5e045be53d2f` on all 35 correct legs and `01b9441f457b407a` on
the 3 wrong ones, 0 nonzero rc, 0 error lines. `POS_GATE` reads `-` on `sgraph` by construction:
the dump lives in the callback, so its absence is that gate's evidence, not a position failure.

**6. Verdict: the speed line stays stopped, fifth measurement of the same line.** Best correct
arm `sentinel` 5.951 vs `ref` 4.970 = **+19.74%** (`sgraph` +20.01% - tied within 0.84 µs/layer,
so the arm that removes the crossing does not buy it back); `both` +28.25%. Parity needs another
**−45.78 µs/layer**, and §3 says that money is in the GEMM shape, not in the plumbing. Line, five
binaries: +21.64 (39), +20.98 (40), +22.13 (41), +20.07 (42), **+19.74** (this one).
`V14_VERDICT=STOP_SPEED_LINE`.

The pair's value remains **capacity**, and the CPU backend is where VmRSS can see it: two ranks
hold 2,636,900 kB of RSS against one machine's 4,477,068 kB (−41.1%, −1.84 GB), 55.140% of the
file each, 1594.9 MiB of UMA device against 3396.8 MiB. Same sentence as Addendum 42, now with a
column that has resolution: **the dual machine is not faster; it is bigger.**

**7. Not done (kept).** The weights-path mechanism above (named, not measured); a per-graph
scheduler split table (`GGML_SCHED_DEBUG=2` produced nothing readable, so "no host node" rests on
`ops=0`, the absent dump and the backend-claim table); the four-rank composition (Addendum 40); a
byte-level proof that the mode-3 loader reads the right experts; the mixed `ngl` ladder and any
capacity-arm long generation; and coverage beyond one model, one prompt and one machine pair.

## 44. Addendum 44 - the mask costs its return trip, not the multiply (2026-12-01, round 47, local)

Addendum 43 ended with a name it could not measure: "what the mask op costs is not that it
crosses, it is what `both` does besides crossing - the `ggml_mul(weights, own)` node that
rewrites the tensor the expert GEMM consumes." One arm, `nomul`, separates the two candidates,
and it says the name was wrong.

**1. The arms (v22 + v23, graph-side only).** `nomul` is the sentinel answer (a foreign id is
pointed at the loader's all-zero expert, so the router weights need no mask to stay correct)
**plus** the mask node `both` builds - same ids, same body, same `cast`/`reshape` - expanded into
the graph and read by nobody. The only difference from `both` is that `weights` is not
multiplied. `nomulraw` is that node *without* the cast and reshape, i.e. in the geometry
Addendum 42 priced for an unconsumed op (<=3.06 µs/layer). The arm line now carries `mul=`
(`mode=both ops=2 ... mul=1` vs `mode=sentinel ops=1 ... mul=0`), and the dead node prints
`TP_MASK_NOMUL ran=1` once per process from inside its body, so "the node ran and nothing read
it" is read back rather than assumed. Both arms answer correctly, bitwise identically to
`sentinel` (18/18 legs).

**2. The split.** 30 legs, 6 arms, one binary pair; client `PIPE p50_ms`, median over the arm's
legs, µs/layer = ms/token x 1000 / 16:

| arm | n | p50 ms/token | ids |
|:--|--:|--:|:--|
| `ref` single machine | 3 | **4.971** [4.970..4.971] | `48ed5e045be53d2f` |
| `both` (2 ops + weights mul) | 6 | **6.353** [6.291..6.520] | ok |
| `sentinel` (1 op, no mask) | 6 | **5.963** [5.921..6.081] | ok |
| `nomul` (2 ops, no mul) | 6 | **6.256** [6.193..6.481] | ok |
| `nomulraw` (2 ops, no mul, no cast) | 6 | **6.062** [5.870..6.163] | ok |
| `ids` (weights unmasked) | 3 | 6.001 | wrong by design |

```
both     - nomul      +6.03 µs/layer  p=0.2316  NOT separable  <- the multiply on weights
nomul    - nomulraw  +12.09           p=0.0022  separable     <- the cast + reshape
nomulraw - sentinel   +6.22           p=0.5606  NOT separable  <- the bare host node
sentinel - both      -24.34           p=0.0022  separable     <- the whole difference
```

A same-night replication on v22 (24 legs, before `nomulraw` existed) gave multiply +2.81 and
node +22.84: the split moves by a few µs with run order, but both matrices put the multiply in
the noise and the node at 18-23. So of the -24.34 µs/layer that removing the mask op buys, **the
multiply on the weights is not it**. The one component that separates on its own is the `cast`
(+12.09): the node that puts the mask tensor back on the accelerator. The bare node is free
(+6.22, n.s.), which is Addendum 42's <=3.06 for an unconsumed op, and the mul consumes a tensor
that has already returned to the device, so it adds little on top. The account closes:
6.03 + 12.09 + 6.22 = 24.34.

**3. Verdict: the speed line stays stopped, sixth binary on the same line.** Best correct arm
`sentinel` 5.963 vs `ref` 4.971 = **+19.96%** (+21.64 Add. 39, +20.98 40, +22.13 41, +20.07 42,
+19.74 43). Parity needs another **-46.47 µs/layer**, and this round shows that is not a node to
remove but the shard's op+shape overhead as a whole. `V14_VERDICT=STOP_SPEED_LINE`.

The pair's value is therefore **capacity, not speed**, and the ledger says it per rank: the
mask arms hold 2,322,327,552 B = **55.140%** of the 4,211,730,432-byte file, 2,497.2 MiB of
device, VmRSS 413.1-413.6 MB; `both`/`ids` hold 53.692% and 2,439.2 MiB; a single machine holds
100.000% and 4,299.2 MiB. About 7.3 GB per rank, 1.7x a single 395: **the dual machine is not
faster; it is bigger.**

**4. Identity.** `runner 7bcee8fc43cfe7dc` (172,888 B) **unchanged from Addendum 43** - rebuilt
from unchanged source and byte-identical, which is the check that no runner source was edited.
`libllama 7060369f3c6c42d0` (6,092,952 B) byte-identical on both ends, `llama-graph.cpp
a1d78d34cfe35cf0` (+3,848 B over v21), `llama-model-loader.cpp 0561fab9` and `include/llama.h
b94f5023` **unchanged**, `libggml-hip`/`libggml-cpu` unchanged by the build on each end
(`85b76cd2`/`14f26248`, `bcabc6d9`). Both ends `BUILD_RC=0`, errors 0, warnings 0. Local
dry-run against the deployed v21 bytes (`f6879a60`): v22 8/8 anchors, v23 8/8 anchors, both
idempotent, +2,862 / +984 B, no dump/position/shape/xop/order/sgraph line touched.

**5. Gates.** 30/30 `LEDGER_GATE`, 30/30 `MASK_GATE` (`mul=` read back per arm), 27/27
`MOE_GATE`, 12/12 `SENTINEL_GATE` (`forced_by` = the arm's env value), **12/12 `NOMUL_GATE`**
(`mode=nomul|nomulraw ops=2 mul=0 gops=0 xops=0`, body's `ran=1` present), 27/27
`RANKS_AGREE`/`RANK_LOGITS_BITWISE`, ids `48ed5e045be53d2f` on all 27 correct legs and
`01b9441f457b407a` on the 3 wrong ones, 0 nonzero rc, 0 error lines, and
`LOGITS_VS_SENTINEL=bitwise_same` on 18/18 `both`+`nomul`+`nomulraw` legs.

**6. Not done (kept).** Why the cast costs 12 and not more or less - that the copy happens is
inferred from which arm separates plus the backend claim table, not from a per-graph split table
(`GGML_SCHED_DEBUG=2` still prints nothing readable); the mul's +6.03 needs a larger n or a
device-constant arm to be priced on its own; the four-rank composition (Addendum 40); a
byte-level proof of the mode-3 loader; the mixed `ngl` ladder and capacity-arm long generation;
and coverage beyond one model, one prompt and one machine pair. The `nff` axis was not
re-measured: the speed line is stopped by the criterion, and chasing parity is not this round's
question.

## 45. Addendum 45 - every custom op costs two islands, and the residual is the collective's placement (2026-12-01, round 48, local)

Addenda 39-44 removed pieces of the graph and priced each one by subtraction. The number they
never explained is `sentinel - ref`: about 66 µs/layer of "everything else". This round adds no
arm that changes an answer. It measures the mechanism that the earlier rounds could only name:
how many times the scheduler cuts the graph, and what disappears when the per-layer collective
does.

**1. The probe (v24, `llama-context.cpp` only).** `TP_SPLIT_PROBE=1` prints one line per
`llama_context::graph_compute()`:

```
TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d n_backends=%d batched=%d
```

`cust` counts nodes whose op is `GGML_OP_MAP_CUSTOM1/2`; `n_splits` is
`ggml_backend_sched_get_n_splits()`. A custom op is claimed by `ggml-cpu` alone, so each one
puts a CPU island in the graph - the claim Addendum 43 made from the backend claim table is now
read out of the scheduler.

**2. The law: `n_splits = 2 + 2 x cust`.** It holds on all 36 lines of every six-layer-per-token
probe leg (and on 18/18 for the single machine):

| arm | nodes | cust | n_splits | p50 ms/token |
|:--|--:|--:|--:|--:|
| `ref` single machine | 937 | 0 | **2** | **4.972** |
| `both` (ids op + mask op + comm op) | 1033 | 48 | **98** | **6.349** |
| `sentinel` (ids op + comm op) | 969 | 32 | **66** | **6.029** |
| `sgraph` (comm op only) | 1097 | 16 | **34** | **5.973** |
| `nff` (comm op only) | 953 | 16 | **34** | **4.661** |
| `moeshard`+`sentinel`, `--tp-no-comm` (wrong by design) | 953 | 16 | **34** | **4.824** |

So the MoE-EP graph is cut 33x more often than the single-machine graph (66 islands vs 2), and
`both` is cut 49x. **The island count is not the price**: `sgraph` removes half of `sentinel`'s
islands (66 -> 34) and buys **+3.44 µs/layer** (p=0.4667, not separable), which is Addendum 43's
+0.84 measured a second way on a different binary.

**3. What does carry the residual: the collective, and where it sits.** `moeshard` + `sentinel`
with `--tp-no-comm` keeps the shard, the widened zero expert and the graph, removes only the
per-layer collective, and answers wrongly by design (ids `2813e27beca83e6a`, the two ranks no
longer equal). It runs **4.824** against `sentinel`'s 6.029:

```
sentinel        - negcomm/sentinel   +1.205 ms/token = +75.28 µs/layer  p=0.0048  <- the collective
sentinel        - sgraph             +0.055 ms/token =  +3.44 µs/layer  p=0.4667  <- the ids host op
nff             - ref                -0.311 ms/token = -19.44 µs/layer  p=0.0357  <- one island count, other axis
nff             - sentinel           -1.368 ms/token = -85.47 µs/layer  p=0.0022
both            - sentinel           +0.321 ms/token = +20.06 µs/layer  p=0.0048  <- the mask op
sentinel        - ref                +1.056 ms/token = +66.03 µs/layer  p=0.0119  (+21.25%)
```

The decisive pair is `nff` vs `sentinel`: **identical communication - `COMM_OPS calls=288
bytes=2,850,816` on both - and 1.37 ms apart.** The bytes are the same and the call count is the
same; what differs is *placement*. In the n_ff shard each rank calls the collective with the same
payload at the same point in its own symmetric work, and the call itself measures 356-493
µs/token (`TP_BUDGET coll_us_per_graph`); in the expert shard the ids and hidden states must
*arrive* before any remote expert can be computed, so the same call measures 610-814 µs/token
because it now contains the other rank's progress. That is the "the GEMM waits for it" half of
the question Addendum 39 left open - and it is worth 70-75 µs/layer, not the 65.6 that was
attributed to the remap op.

**4. Verdict: the expert shard's speed line stays stopped; the other axis is the one that fits.**
Best `moeshard` arm `sgraph` 5.973 vs `ref` 4.972 = **+20.14%** (+21.64 Add. 39, +20.98 40,
+22.13 41, +20.07 42, +19.74 43, +19.96 44): parity would need another **-47.06 µs/layer**, and
the round shows that money is in the collective's dependency, not in any op that can be removed.
`nff` - the load-time n_ff axis, correct, same 53.692% capacity footprint - reads **4.661** =
**-6.26%** against the single machine (p=0.0357 at n=5/3), with a slightly worse p99 (+0.213 ms).
This does not lift the stop for `moeshard`: a different axis was measured. What it does say is
that if the pair is used for capacity, **the axis to default to is `n_ff`**, because it holds the
same 2,261,379,072 B / 53.692% / 2,439.2 MiB as `both` and does not pay the routing-dependent
collective.

**5. Two recorder failures, both kept.** (a) The first matrix ran the `nff` arm as
`MODE=moeshard MASK_OPS=nff`; `nff` is a shard mode, not a mask value, so the parse fell back to
`both` and those five legs are `both` a fifth time (`MASK_GATE=0 want=nff got=both`). They stay in
the record; the corrected arm is the `r48-nffx-*` set. (b) `SPLITS_GATE` first claimed `nff` and
`sgraph` carry no host node; both keep the per-layer collective, which *is* a custom op, so the
gate read `SPLITS_GATE=0 custs=16` while the arm was right and the gate was wrong. Fixed, and the
strict reading re-run on the same arms. A third, smaller one: the `nff` legs inherited
`EXPECT_LOAD=0` from the expert-shard arms, so `MOE_GATE` failed on an arm whose own counter
(`moe_sliced=0 moe_load_split=48`) was exactly right; re-read once with the default expectation.

**6. Identity.** `runner 7bcee8fc43cfe7dc` (172,888 B) **unchanged from Addendum 44** - rebuilt
from unchanged source, byte-identical. `libllama 34089c3af513e4d5` (6,093,104 B) byte-identical
on both ends, `llama-context.cpp 05512b8b` (+909 B over round 47's `3a9866fe`), `llama-graph.cpp
a1d78d34`, `llama-model-loader.cpp 0561fab9`, `include/llama.h b94f5023` **unchanged**,
`libggml-hip`/`libggml-cpu` unchanged by the build on each end (`85b76cd2`/`14f26248`,
`bcabc6d9`). Both ends `BUILD_RC=0`, errors 0, warnings 0. The probe's first version used
`gf->n_nodes`/`gf->nodes[i]` and both builds stopped in one second with four "invalid use of
incomplete type 'struct ggml_cgraph'" errors; the fix is stepwise (the broken text is replaced in
the tree that already carries it, exactly as v16 had to be in round 41) and the local dry-run
reproduces the tree both ends actually had (`b6783a94`, 190,761 B) and shows the mended result is
byte-identical to a clean apply.

**7. Not done (kept).** Why the collective's *measured* duration differs by ~250 µs/token with
identical bytes and call counts - "the call contains the other rank's progress" is the reading
that fits every number here, but it is not instrumented per call; the four-rank composition
(Addendum 40); a byte-level proof of the mode-3 loader; capacity-arm long generation and the
mixed `ngl` ladder; and coverage beyond one model, one prompt and one machine pair.

## 46. Addendum 46 - the collective's content is measured, and it is a ninth of the gap (2026-12-01, round 49, local)

Addendum 45 closed with one sentence it could not measure: *"the call contains the other rank's
progress"* fit every number, and the split table was still the only instrument on the graph side.
This round asks the transport itself, per call, and puts the island law on the same footing as the
other gates. Two changes, no answer changes, one correction to Addendum 45's arithmetic.

**1. v25, `llama-context.cpp` — the island law becomes a checked field.** Addendum 45 recorded
`n_splits = 2 + 2*cust` on 54 lines and read it by hand. The line now carries the verdict and a
violation prints its own row:

```
TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d law=%d n_backends=%d batched=%d
TP_SPLITS_LAW_VIOLATION step=%d cust=%d n_splits=%d want=%d
```

The check sits inside the round-48 probe guard, so nothing off the probe path pays for it. The law
holds on every line of every probe leg this round (5 legs, 18 lines for the single machine, 36 for
the two-rank arms), and `LAW_GATE=1` on all five:

| leg | nodes | cust | n_splits | law |
|:--|--:|--:|--:|--:|
| `ref` | 937 | 0 | 2 | 1 |
| `nff` | 953 | 16 | 34 | 1 |
| `sentinel` / `ids` | 969 | 32 | 66 | 1 |
| `both` | 1033 | 48 | 98 | 1 |

**2. v25, the runner side — one row per collective, from the transport's own phase split.** The
MoE collective is an `allreduce` (`moe.*` tags), which had no phase pointer; `roce::allreduce`
gains the optional `ExchPhases*` the allgather already had, and both comm callbacks ask for it when
`TP_CALL_LOG=<path>` is open. Each call writes
`step seq tag bytes us post_us wait1_us wait2_us move_us first entry_us`, and the report gains
`TP_CALL_SUM calls=… first_send=… first_recv=… us_mean=… post_us_mean=… wait1_us_mean=…
wait2_us_mean=… move_us_mean=…`. `first=s` means the local SEND completed before the peer's message
arrived, `first=r` the opposite; the fold uses that to name the *second* wait for what it was (for
`first=s` it is the peer's SEND arriving; for `first=r` it is our own SEND completing, i.e. the
peer's receive side). 288 rows per side per leg, and `rows == calls` is a gate (`CALL_GATE=1`
4/4).

**3. What the call contains, per arm (one instrumented leg per arm, 288 calls, client side).**

| arm | us | post | move | wait1 | wait2 | peer arrival | own send | first s/r |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| `sentinel` | **48.24** | 0.01 | 0.01 | 9.51 | 36.56 | **34.45** | 11.62 | 155/133 |
| `both` | 34.48 | 0.01 | 0.03 | 9.83 | 22.35 | 20.80 | 11.38 | 148/140 |
| `ids` (wrong) | 34.12 | 0.01 | 0.01 | 8.19 | 23.76 | 21.29 | 10.66 | 137/151 |
| `nff` | **21.45** | 0.02 | 0.01 | 10.43 | 8.81 | **12.29** | 6.96 | 106/182 |

Server side is the mirror (`sentinel` 38.19 us / peer arrival 25.65; `nff` 27.62 / 17.11; `both`
41.58 / 29.06), which is what a rendezvous looks like from both ends.

**The prediction this round was built to fail.** `sentinel` and `nff` carry the same 8192 B payload
and the same 288 calls, so `post` (fill the staging buffer) and `move` (copy out) must not move:
they do not (Δ `-0.00` and `+0.00` µs). Of the `+26.78 µs/call` difference, `+27.75` is the two
completions and **+22.17 of it (83%) is the peer's message arriving late**; our own SEND completing
costs `+4.66`. So the reading Addendum 45 borrowed is now a measurement: on the expert axis the
same bytes arrive later, because the other rank is still computing when we get there.

**4. And the correction: that is a ninth of the gap, not most of it.** The clean legs' own
per-graph collective budget (`TP_BUDGET coll_us_per_graph`) separates the arms by far less than the
per-token p50 does:

| arm (clean legs, median of 3) | coll_us_per_graph | p50 ms/token |
|:--|--:|--:|
| `sentinel` | 665.2 | 5.956 |
| `both` | 706.5 | 6.373 |
| `ids` | 639.2 | 5.911 |
| `nff` | 524.8 | 4.657 |

`sentinel - nff` is **+140.4 µs/token inside the collective = 8.8 µs/layer**, and **+1.299
ms/token = 81.19 µs/layer** on the step. So of the placement penalty Addendum 45 assigned to "the
GEMM waits for it", only about **11% is inside the collective at all**; the other **72 µs/layer
happens outside every collective callback**, where this instrument cannot see who waits. Addendum
45's number was a whole-step number and its label was the call's - the direction survives (the
peer-arrival half dominates), the magnitude does not. The next candidate is therefore not another
collective knob: on the expert axis the GEMM indexes a 33-slice tensor with a route-dependent set
of eight, while the n_ff axis halves a symmetric GEMM, and both carry the same 11% collective
share (`coll_share_pct` 11.38 vs 11.35) while being 21% apart on the step. That is a statement
about shapes and locality, and it is not measured here.

**5. Timing and the verdict (clean legs only; every `-call`/`-split` leg excluded).**

| arm | n | p50 ms/token [min..max] | p99 | steady | tok/s |
|:--|--:|:--|--:|--:|--:|
| `ref` (single machine) | 3 | **4.975** [4.967..4.979] | 5.470 | 5.00 | 198.25 |
| `sentinel` | 3 | **5.956** [5.873..5.959] | 6.991 | 6.00 | 165.10 |
| `both` | 3 | **6.373** [6.373..6.411] | 7.457 | 6.30 | 154.19 |
| `nff` | 3 | **4.657** [4.623..4.684] | 5.664 | 4.60 | 206.45 |
| `ids` (wrong by design) | 3 | 5.911 [5.902..5.988] | 6.774 | 5.80 | 167.71 |

```
sentinel - ref     +0.981 ms/token = +61.31 µs/layer  (+19.72%)
both     - ref     +1.398         = +87.38           (+28.10%)
both     - sentinel +0.417        = +26.06           the mask op
nff      - ref     -0.318         = -19.87           (-6.39%)
nff      - sentinel -1.299        = -81.19
ids      - both    -0.462         = -28.88           wrong by design
```

The criterion is unchanged: best correct `moeshard` arm `sentinel` **+19.72%** over the single
machine - the eighth binary to land in 19.7-22.1% (+21.64, +20.98, +22.13, +20.07, +19.74, +19.96,
+20.14 before it) ⇒ **`V14_VERDICT=STOP_SPEED_LINE` stands**, and parity at ≤5% would need another
**-45.77 µs/layer**. `nff`, the other axis, is **-6.39%** with p99 +0.194 ms.

**6. What the pair is for, restated with this round's own ledger.** Two ranks hold
**2,261,379,072 B = 53.692%** of the file each (`both`, `nff`), **2,439.2 MiB** of device and
**VmRSS 413,340-414,924 kB**; the sentinel family holds **2,322,327,552 B = 55.140%** and
**2,497.2 MiB**; one machine holds **100.000%**, **4,299.2 MiB**, VmRSS 409,248-409,528 kB. At the
same per-rank device budget that is a ~7.3 GB file against 4.3 GB: **the pair is not faster, it
holds a bigger model** - and the axis to default to for that job is `nff` (same footprint as
`both`, less than the sentinel family, and the only correct arm that is faster than one machine).

**7. Two recorder failures, kept.** (a) The gate exported `TP_CALL_LOG=$OUT-$H.calls` for the client
while `CALL_GATE` looked for `$OUT-cli.calls`; the smoke leg read `cli_rows=0/288` and failed the
gate on a file that existed under the hostname-keyed name. The client's file is now `-cli` because
the client always runs on the gate's own host. (b) The first version exported it *before* `$OUT`
existed, and the smoke leg died in `OUT: unbound variable` before any model load - the two-axis
lesson from round 43 (a variable that only exists later) in its cheapest form. Also worth writing:
the applier's dry-run check "the patch must be a pure insert" is wrong for a patch that rewrites one
statement; v25 adds 14 lines and removes 3, and the check now proves the removals all belong to the
`v24` print statement instead.

**8. Statistical honesty.** Three legs per arm is what this round ran (the budget went into the two
instrumentations), and the exact permutation test on 3+3 can never go below **p=0.10** (2 of 20
relabellings): every comparison above reads `p=0.1000`, which is the floor, not a result. The
sign/magnitude reading here rests on 20 legs whose smallest arm spread is 22 µs, and on the earlier
binaries' n=6 legs where separability was available.

**9. Identity.** `runner 449db25e2b56b79a` (177,120 B) **changed** - unlike rounds 46-48, where an
unchanged runner was the evidence: `comm_op.cpp`/`comm_op.h` and `tools/roce/ops.{h,cpp}` are
compiled into it. `runner.cpp ac11df6c` **unchanged**. `libllama abdcd189bad3b4a4` (6,093,104 B)
byte-identical on both ends; `llama-context.cpp 87491f95` (+586 B over round 48's `05512b8b`),
`llama-graph.cpp a1d78d34`, `llama-model-loader.cpp 0561fab9`, `include/llama.h b94f5023`
**unchanged**; `libggml-hip` A `85b76cd2`/B `14f26248` and `libggml-cpu bcabc6d9` unchanged by the
build on each end; both ends `BUILD_RC=0`, errors 0, warnings 0. Gates across 20 legs: `LEDGER_GATE`
20/20, `MASK_GATE` 20/20, `MOE_GATE` 16/16, `SENTINEL_GATE` 4/4, `SPLITS_GATE` 5/5, `LAW_GATE` 5/5,
`CALL_GATE` 4/4, `ARM_GATE` 15/15 (the `ids` arm must differ, and does, four legs); ids
`48ed5e045be53d2f` on every correct leg, `01b9441f457b407a` on the wrong arm; 0 nonzero rc, 0 error
lines.

**10. Not done (kept).** The 72 µs/layer that is *outside* the collective has no instrument yet -
the per-call phase split cannot see it, and the per-node path would need a scheduler hook; the
mode-3 loader's byte-level proof; four ranks for the 2x2; capacity-arm long generation and the
mixed `ngl` ladder; and coverage beyond one model, one prompt, one pair of machines.


## 47. Addendum 47 - libggml-hip is one file on both ends, and the clean-tree entry point had been broken for fourteen rounds (2026-12-01, round 50, local)

**1. Why this round exists.** Every GPU number since round 32 has carried the same sentence: the
two ends each build `libggml-hip.so.1.0.0` from the same sources and get different bytes. Rounds 32
and 34 argued from object files (148 of 150 identical), ELF sections (11 of 31 byte-identical
including `.hip_fatbin`), `.comment` (identical character for character) and the backend-claim table
that this is *one implementation compiled twice*, and addendum 31 concluded it on the section level.
That was a judgement, not an identity: the trees those builds came from had patches applied on top
of each other, each end ran its own `git archive`, and no round after 32 proved the *inputs* were
byte-identical. So the caveat stayed attached to every GPU measurement while the tree moved on. This
round moves it off by construction rather than by argument: one tree, one path, one command line,
one toolchain, and then a GPU experiment that says whether the arithmetic is the same.

**2. Three findings, and only one of them is the answer.** The 248-byte difference had exactly one
cause, and getting to it required repairing two things that only a from-scratch build can expose.

(a) **The compiler's C++ headers were different, and the fix is one flag.** Measured directly on
both ends with the toolchain's own driver, not inferred from the object files:

```
/usr/bin/hipcc -E -x c++ -v /dev/null        ->  A: /usr/include/c++/15      B: /usr/include/c++/16
/usr/bin/hipcc -E -x c++ -v --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 /dev/null
                                             ->  A: /usr/include/c++/15      B: /usr/include/c++/15
```

`host-b` carries two GCC installations (`15` and `16`, both header trees present) and clang picks
the highest, so the same `.cu` TU at the same absolute path, with a byte-identical command line,
included a **different libstdc++** on each end. The change is `-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`
appended to the configure line: both ends now resolve `c++/15`. This is the "different toolchain"
class, not incremental residue, not a CMake cache, not the build time, not an embedded path, not
compilation-unit order — the other four candidates were each ruled out by construction (fresh tree,
fresh build directory, `SOURCE_DATE_EPOCH`, identical absolute path, one `-j32` build of the same
sources) and the fifth was ruled out by the driver above.

(b) **The TP applier's from-scratch entry point had been broken since v11 (round 36), for fourteen
rounds.** Replaying the chain on a pristine tree aborted with `llama-graph.cpp: v11 tp_pre anchor
matched 0 times`, because `v11` rewrites the *unguarded* line `const bool tp_pre = g_tp_shard.axis == 2;`
while `V8_MOE` already emits the guarded form — v8 was written after v11 and the chain was never
replayed end to end afterwards. Rounds 33-49 each applied "the next patch" to an already-patched
tree, which is the only path that was ever exercised. The repair is one marker in `patch_v11_gc`:
when the anchor is absent but v8's guarded line is present, normalise that line to the marker v11
would have written (`// E3 R36 tp_pre`), which is also what v18 anchors on. No graph statement
changes.

(c) **Both ends carried a stale base MOE_TRACE header.** The copy in `~/e3/patch/moe-trace/src/`
was a 11:50 file that predates round 23's `step` key, so the from-scratch build died in
`llama-graph.cpp:308: 'ubatch_seq' is not a member of 'llama_moe_trace'` — v14's dump needs the
counter the deployed tree's header has. The workspace copy (`2b6a488e`) is the one the deployed
tree was built from; pushed to both ends, the freshly patched header comes out `393e11aa`, which is
**the deployed tree's own header hash**. The base artifact had drifted from the tree it describes,
and that drift is only visible from a clean tree.

**3. The inputs, exactly.** One tarball: `git archive HEAD` of `~/src/llama-k1` on A (`79c69f4b`),
`ea71b345…`, 38,864,570 B, shipped over rail0 and **sha256-verified on B before extraction**. One
absolute path: `~/src/e3-eq` on both ends, same depth, same name — so every path the compiler
embeds is the same string on both machines by construction. One patch chain, applied by the same
applier on both ends (`67cfb5c4`): `apply_moe_trace.py` then `apply_tp.py` (v6..v25 from scratch),
`TPPATCH_RC=0`, and the six patched source files come out byte-identical on both ends. One command
line, recorded verbatim in the build log:

```
cmake -S ~/src/e3-eq -B ~/src/e3-eq/build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON
  -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON
  -DGGML_NATIVE=ON -DGGML_BUILD_EXAMPLES=OFF -DGGML_BUILD_TESTS=OFF
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  -DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15
```

`LC_ALL=C LANG=C TZ=UTC SOURCE_DATE_EPOCH=1764547200`; clang 24.0.0 (`/opt/rocm/core-10.2/bin/hipcc`)
and gcc 15 on both; `libstdc++.so.6` `5bb0d213` and `libamdhip64` `3eb7b537` on both; cmake 4.2.3 and
binutils 2.46 on both; `BUILD_RC=0`, errors 0, warnings 13 on both (123 s / 122 s).

**4. The result.** Five libraries, 150 objects, one file per name:

```
libggml-hip.so.1.0.0    A 7d3242a150366052  83,676,552    B 7d3242a150366052  83,676,552   SAME
libllama.so.1.0.0       A 65e848f797dd967b   6,093,104    B 65e848f797dd967b   6,093,104   SAME
libggml.so.1.0.0        A 47cd9d9d16d4bc1d      59,552    B 47cd9d9d16d4bc1d      59,552   SAME
libggml-base.so.1.0.0   A 7e16892576621ccd   1,002,776    B 7e16892576621ccd   1,002,776   SAME
libggml-cpu.so.1.0.0    A 49d009320fd890b5   1,707,856    B 49d009320fd890b5   1,707,856   SAME
LIB_SAME=5 LIB_DIFF=0        OBJ_SAME=150 OBJ_DIFF=0 OBJ_ONE_SIDED=0
```

The two executables that link these libraries come out as one file each as well, built on both ends
against this tree with the same `g++ -std=c++17 -O2 -march=native` command line (0 warnings each):
`runner50 a83e467d4cbac6f0` 177,120 B and `comm_pair50 5167432501efc8d9` 171,736 B.

Against rounds 32-49: `libggml-hip` was A `85b76cd2` 83,676,544 / B `14f26248` 83,676,296. The
unified file is **neither end's old file** — it is 8 B larger than A's old one and 256 B larger than
B's old one, because it is the first build of this tree in which the `.rodata`/`.text` dead-block
difference and the `std::` algorithm instantiations came from the same headers. The section-level
diff this round was prepared for (readelf tables, `objcopy` per-section hashes, `.comment`,
`strings` for embedded paths) **was not needed: there is nothing to diff.** That is the honest
status of the escape hatch — written, deployed, not triggered.

**5. The GPU proof, because a byte-identical library is not a computation.** `runner50`
`a83e467d` (177,120 B) built on both ends against the fresh tree, both ends resolving
`libggml-hip 7d3242a1` through the binary's own RUNPATH (`ldd` and `readelf -d` agree). Three legs
per machine, greedy (the runner has no sampling options), `--ngl 99`, threads 16, the runner's own
5-token prompt: two at `-n 8`, one at `-n 16` for continuity with every round since 32.

- **Within a machine**: ids and logits are byte-identical between the two `-n 8` legs (`SELF_IDS_AGREE=1`,
  `SELF_LOGITS_BITWISE=1`). A machine that cannot reproduce itself cannot be compared with another.
- **Across machines, `-n 8`**: ids `7785,15,187,187,510,5347,273,253`, ids file sha `e6f218c7`, logits
  file sha `ba12c9e4` (1,609,728 B) — **equal on both ends**. Measured, not asserted: `n=402432`
  floats, `ndiff=0`, `max_abs=0.000000e+00`, scale 18.686060, **`rel_max=0.000000e+00`** (threshold
  1e-6), per-element ratio `0.000000e+00`, `bytes_equal=1`.
- **Across machines, `-n 16`**: ids fnv `48ed5e045be53d2f`, text fnv `db7f535faf5883ab`, logits sha
  `c957eca747f7c90d` (3,219,456 B) — equal on both ends, `n=804864`, `ndiff=0`, scale 21.122356,
  `rel_max=0.000000e+00`.
- **Continuity**: `48ed5e045be53d2f` is the ids reference every round since 32 has printed, and
  `c957eca747f7c90d` is round 40's recorded single-machine reference logits hash. So the unified
  build computes *the same numbers as the binary those rounds measured*, and the operational claim
  is stronger than the one asked for: not "within 1e-6" but "the same bytes", twice per machine and
  across machines, at two generation lengths.

**6. What this changes about earlier GPU numbers.** The old pair was also numerically identical —
round 32 ran one binary against each machine's own library and got `48ed5e045be53d2f` and
`c957eca747f7c90d` on both. So no published number is invalidated. What changes is the *kind* of
claim available: "two builds agreed once, in one run" becomes "two builds are one file". The
practical consequence is in sample size and in the tail: a difference in the last ulp of a rounding
constant could not have shown up in ids at all, and a 248-byte code difference is not something a
leg matrix can bound. That gap is now closed at its source, and the standing caveat sentence can be
retired for builds that use the pinned configure line.

**7. What this does not do, stated so it is not assumed.**
- **The fix is a pin, not a machine change.** `host-b` still has `c++/16` installed; any build that
  omits `--gcc-install-dir` silently gets the other headers again. The pin lives in the build
  scripts (`e3/scripts/r50_drive.py`), and a hand-run `cmake` inherits the risk. Installing one GCC
  version on both ends would be the durable version of this, and was not attempted.
- **The deployed tree was not rebuilt.** `~/src/tp-r32` still holds A `85b76cd2` / B `14f26248`, so
  the 395s' *deployed* libraries are unchanged by this round; promoting `e3-eq`'s build is a separate
  act with its own leg matrix.
- **The fresh tree is code-identical to the deployed one but not source-identical:**
  `llama-graph.cpp` comes out `f2d27d7f` against the deployed `a1d78d34`, and the whole difference is
  comments — rounds 38-49 edited comment placement in the deployed tree and the from-scratch chain
  never carried those edits. Every code line matches. It is worth writing down because a future round
  that compares tree hashes will see it and should not read it as a change.
- **Scope of the proof**: one model (olMoE q4_k_m), one prompt (the runner's built-in 5-token one),
  one pair of machines, `-n 8` and `-n 16`, `--ngl 99`. The mixed-`ngl` ladder, the TP legs and the
  speed line were not re-run — the objective for this round excludes the speed line, and the TP arms'
  numbers do not depend on which of the two libraries ran because those numbers were already shown
  to be bitwise equal across the pair.

**8. Identity and evidence.** `git archive` HEAD `79c69f4b`, tarball `ea71b345…` (38,864,570 B,
sha256 verified on B); tree `~/src/e3-eq`; applier `67cfb5c4` (v11 repair), base header `2b6a488e`;
patched sources identical on both ends (`llama-graph.cpp f2d27d7f`, `llama-context.cpp 87491f95`,
`llama-model.cpp 2534e65b`, `llama-model-loader.cpp 0561fab9`, `include/llama.h b94f5023`,
`llama-moe-trace.h 393e11aa`); `runner50 a83e467d`; libraries as in §4. Evidence:
`e3/state/r50-pre-{A,B}.txt`, `r50-tar.txt`, `r50-tar-ship.txt`, `r50-tree-{A,B}.txt`,
`r50-build-{A,B}.txt`, `r50-libs-fold.txt`, `r50-gpu-{A,B}.txt`, `r50-gpu-{A,B}-leg{1,2,3}.{ids,logits}`,
`r50-run-*.txt`; scripts `e3/scripts/r50_drive.py`, `r50_push.py`, `r50_gpu.sh`, `r50_fold.py`,
`r50_rel.py`, `r50_commit.py`. Not pushed; no speed line re-opened; no frozen item touched.


## 勘误（2026-12-01）— G12 的前置条件

本文 §4 写着 "G12 still waits on a human answer about whether a sixth shard exists (five shards carry
1042 of the declared 1043 tensors, and the publication-side manifest lists five)"。**这句不成立**：
第 6 片以 engram 表的形式发布，文件自身声明 `split.no=5`，三份清单各有 7 项且包含它；
按分片后缀命名后 6/6 在盘、张量合计 1043、加载通过（`size=265,815,340,768`、`params=748,494,643,824`）。
G12 的卡点不是片源，而是整集 247.57 GiB 对 124 GiB 单机。详见 ADR-0017 勘误。
