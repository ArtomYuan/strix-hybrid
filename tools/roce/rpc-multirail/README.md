# rpc-multirail — plug the two-rail RoCE transport into `--rpc`

The transport in `tools/roce/` is a standalone library (T1/T2). This directory is the patch that
puts it *behind* `ggml-rpc`, i.e. the path `llama-cli --rpc` actually uses, so the work shows up in
a real distributed run instead of only in `roce-bench`.

## What it fixes in the fork's transport

`ggml/src/ggml-rpc/transport.cpp` already negotiates RDMA, but:

1. `rdma_probe()` hard-codes `const uint8_t ib_port = 1;`. The GID is then chosen by matching the
   *local* TCP address against the GID table, so any RPC endpoint reached through the **second**
   rail's address matches nothing and silently falls back to TCP. Measured before the patch:
   endpoint on rail0 moved 1,102,091,050 port-1 counter units and 0 on port 2; endpoint on rail1
   moved **0 on both ports** (plain TCP).
2. One QP per connection: the second rail never carried anything.

## What the patch does

- probes every port (`phys_port_cnt`) instead of port 1, still selecting the GID by address and
  preferring RoCE v2;
- gives each connection up to two rails: the second borrows the first's `ibv_context`/PD/completion
  channel and only adds QP/CQ/MR;
- keeps the wire format unchanged: the multirail capability lives in the unused high byte of the
  24-byte caps blob (`psn` is a 24-bit field), so an older peer reads zeros and keeps the original
  single-QP stream — compatible in both directions, `RPC_CONN_CAPS_SIZE` untouched;
- after the primary rail is live, exchanges a 24-byte `{qpn, psn, gid}` descriptor symmetrically
  **over the TCP control socket** and brings the second QP to RTS; only if both sides probed a
  second rail. Over RDMA it costs 250–450 ms per connection: a SEND that arrives before the peer's
  QP reached RTS is dropped and only recovered by the retransmission timer;
- frames every SEND as a 16-byte header + up to 256 KiB payload, with the rail id inside the frame,
  so a retry can never be misread by the peer; the receiver reassembles by frame `seq`, because two
  rails are two completion queues polled in a fixed order and arrival order is not send order;
- keeps the per-socket registered footprint inside a default 8 MiB `RLIMIT_MEMLOCK`: 8 recv slots
  per rail, not 24. At 24 the second rail's `ibv_reg_mr` fails with ENOMEM and the rail disappears
  silently — which is exactly what had happened on one of the two hosts;
- `GGML_RPC_NO_RAIL2=1` — single rail, for testing the negotiation downgrade;
- `GGML_RPC_NO_STRIPE=1` (or `GGML_RPC_STRIPE=0`) — **striping is now the default**
  (owner decision 2026-11-30, ADR-0018 addendum 6): payload chunks alternate between the two rails.
  It used to be opt-in while the give-up bound was one frame too small; that was fixed (addendum 3),
  and two gates ran it green — 30 legs / 390 connections with byte-identical payloads on both ends
  in the request direction (addendum 4) and 3 legs with identical response digests, including legs
  with a rail physically down (addendum 5). The off switch keeps every payload on the rail the
  connection arrived on while both rails are still brought up and monitored.
  `GGML_RPC_STRIPE=1` is still accepted and is a no-op now.
- Note on the default change: the sources in this directory are the post-image, but the two 395s
  still run the previous build (no-stripe default) until re-deployed. Re-deploying means rebuilding
  both ends from this tree and re-running the byte gate — see `e3/artifacts/rpc-multirail.md`.

## Applying it

Two equivalent routes; both were used.

```bash
# A. exact copy (what was deployed on both 395s; deterministic)
#    take the post-image from a tree where the applier already ran

# B. idempotent block splice against the pristine file
python3 apply_rpc_multirail.py path/to/ggml/src/ggml-rpc/transport.cpp
python3 apply_rpc_sizecheck.py path/to/ggml/src/ggml-rpc/ggml-rpc.cpp
python3 apply_rpc_tensorhash.py path/to/ggml/src/ggml-rpc/ggml-rpc.cpp
python3 apply_rpc_tensorhash2.py path/to/ggml/src/ggml-rpc/ggml-rpc.cpp
```

`transport-multirail.diff` is the reviewable form against the fork's file.
`apply_rpc_sizecheck.py` is not about multirail: it adds the missing log lines at the three
`return false` sites in `send_rpc_cmd`, which otherwise surface only as
`Remote RPC server crashed or returned malformed response`.
`apply_rpc_tensorhash.py` / `ggml-rpc-tensorhash.diff` are observation only: both ends print
`TENSORHASH side=… name=… off=… n=… fnv=…` for every `SET_TENSOR` payload so the two logs can be
compared as multisets. It has to write with `fprintf(stderr, …)`, not `LOG_INFO` — ggml writes the
log prefix and the message separately, and 13 connection threads then glue the tail of one line
onto another, which makes two identical payload sets look different.
`apply_rpc_tensorhash2.py` / `ggml-rpc-tensorhash2.diff` extend the same gate to the **response**
direction and tag every line with `dir=set|get|get2d` (plus `via=sync|async` on the client's SET
lines): the client hashes the buffer a `GET_TENSOR`/`GET_TENSOR_2D` response landed in, inside the
dispatcher, which covers the synchronous callback and `get_tensor_async` with one insertion, and the
server hashes the response vector it is about to put on the wire. Compare per `dir` — a mixed
multiset would let a missing response payload hide behind a request one.

Note on reproducibility of `ggml-rpc.cpp`: this tree's `git HEAD` is upstream, so the post-image is
the fork's working-tree file plus `apply_rpc_sizecheck.py` plus `apply_rpc_tensorhash.py` plus
`apply_rpc_tensorhash2.py`. Only the last diff is meaningful in isolation; the appliers are
idempotent and anchored, in that order.

Rebuild both ends from the same tree — the caps byte layout is shared, so a mixed pair is not
supported:

```bash
cmake --build build --target llama-cli ggml-rpc-server -j
```

## Verified / not verified

Verified (measured, both ends rebuilt clean, same `transport.cpp` sha256 on both hosts): 13/13
connections report `RDMA(2 rails)` on **both** ends, with the process' `RLIMIT_MEMLOCK` printed next
to the footprint it needs; an endpoint reached over rail1 runs RDMA at full payload rate on port 2
with port 1 untouched (1,102,090,089 vs 1,089 counter units); per-connection setup is back to ~20 ms
after the descriptor moved to TCP; single-rail framing carries the whole workload (3 runs, 0 errors,
2.3–2.7 s wall); `avg_sync` 0.43 ms versus 0.49 ms for TCP at equal throughput (~900 MB/s, PCIe x4
bound).

Striping: 30 runs over 390 connections, every run exit code 0, 13/13 connections on both rails, zero
error lines, and the payload set the client handed to the transport is byte-identical to what the
server received (296 payloads / 4,154,181,596 B per run, compared as a hash multiset). A rail pulled
mid-run also ends with exit code 0 and the same byte-identical payload set.

Response direction: every `GET_TENSOR` response is now gated too — 17 responses / 3,420,672 B per
run, identical digest on both ends, and identical again with striping off. In the run where the
pulled rail was held down past the end of the client (link back 18.3 s after the pull, client gone
after 14.3 s) the whole logits phase crossed the surviving rail with exit code 0 and a
byte-identical response set. A three-run block that pulls the rail on **every** run (waiting for
`LOWER_UP` in between) also ends 3/3 clean with the same two digests.

Not verified: striping as the *default* (it is opt-in and changing that needs an owner decision); a
`GET_TENSOR_2D` / `SET_TENSOR_2D` gate (llama.cpp uses the 1-D calls, so the 2-D observers have no
measured line behind them); and the ~4 s it still takes to notice a pulled rail — the local-ack
`timeout` is not the knob it looks like, because the driver reports 16 regardless of the value
requested.

Details, raw numbers and the open items: `e3/artifacts/rpc-multirail.md` in the workspace state
(`e3/` is not part of this repository), and ADR-0018 §"Addendum — RPC wiring" / §"Addendum 4".
