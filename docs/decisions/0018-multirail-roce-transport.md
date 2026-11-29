# 0018 — Dual-rail RoCE v2 with a self-built multirail transport (M1)

**Date:** 2026-11-30
**Status:** accepted (local only — the branch is not pushed)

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
