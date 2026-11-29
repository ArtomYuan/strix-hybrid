#!/usr/bin/env python3
"""Round 9: extend the payload byte gate to the response direction (GET_TENSOR / GET_TENSOR_2D).

Round 8 closed the request direction: the client hashed every SET_TENSOR payload it handed to the
transport, the server hash-continued the same bytes it drained off the socket, and the two logs
matched as multisets. Two things were left open: the response direction had no gate at all, and
`RPCDBG3 calls ... GET=0` made it look as if GET never happens.

GET does happen, just not where that counter looks. llama.cpp reads logits with
`ggml_backend_tensor_get_async` (src/llama-context.cpp), which goes through `send_async` and so
never increments `g_rpc_send_n[...]`, which is only bumped inside `rpc_dispatcher::send`. Measured
on the patched build: 17 GET responses per leg, every one of them visible here and none of them
visible in RPCDBG3. The same measurement closed the 296-vs-281 SET gap the other way -- all 296
SET payloads go through `send()` (`via=sync`, zero async), and 281 is simply the value of the
counter at the *last printed* report: `rpc_dbg_report` fires only when `syncs % 50 == 0`, so the
15 SET calls of the final eval (embd / inp_pos / out_ids / attn_inp_* per-token inputs) land after
the last 50-sync snapshot. 281 = SET lines before the last RPCDBG3 line, exactly.

Two things happen here:

1. Every existing SET_TENSOR observer line gains `dir=set via=sync|async`. This is what turned the
   two open claims into measurements: no async SET exists, so the gap is the counter's snapshot
   behaviour and not a second code path.
2. The client dispatcher hashes the buffer a GET/GET2D response landed in (`msg->output`, right
   after `send_rpc_cmd` returns and before the completion is signalled -- this covers both the
   synchronous callback and the async one with a single point), and the server hashes the
   `response` vector it is about to put on the wire. Same FNV-1a, same (name, off, n) key.

Observation only: no branch, no buffer size, no control flow changes. Base is the round-8
deployment (ggml-rpc.cpp sha256 fa2305061fcd6a7560ed6e6de34ffc223f269d97bde76d5c5591b01261182c4d,
reproduced from e3/state/r8-ggml-rpc.cpp through apply_rpc_sizecheck.py + apply_rpc_tensorhash.py).

Idempotent: safe to run repeatedly. Usage: python apply_rpc_tensorhash2.py <ggml-rpc.cpp>
"""
from __future__ import annotations

import sys

MARK = "TENSORHASH2"

# ---- request direction: only tag the existing lines -----------------------------------------
SET_SYNC_OLD = """        fprintf(stderr, "TENSORHASH side=client name=%s off=%zu n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, fnv_hash((const uint8_t *) data, size));
    }
    auto request = std::make_shared<rpc_msg_set_tensor_req>"""

SET_SYNC_NEW = """        fprintf(stderr, "TENSORHASH side=client dir=set via=sync name=%s off=%zu n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, fnv_hash((const uint8_t *) data, size));
    }
    auto request = std::make_shared<rpc_msg_set_tensor_req>"""

SET_ASYNC_OLD = """        fprintf(stderr, "TENSORHASH side=client name=%s off=%zu n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, fnv_hash((const uint8_t *) data, size));
    }
    rpc_writer writer("""

SET_ASYNC_NEW = """        fprintf(stderr, "TENSORHASH side=client dir=set via=async name=%s off=%zu n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, fnv_hash((const uint8_t *) data, size));
    }
    rpc_writer writer("""

SERVER_SET_OLD = """    fprintf(stderr, "TENSORHASH side=server name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
            tensor->name, offset, size, th_hash);"""

SERVER_SET_NEW = """    fprintf(stderr, "TENSORHASH side=server dir=set name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
            tensor->name, offset, size, th_hash);"""

SERVER_CACHE_OLD = """        fprintf(stderr, "TENSORHASH side=server name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, hash);"""

SERVER_CACHE_NEW = """        fprintf(stderr, "TENSORHASH side=server dir=set name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, hash);"""

# ---- response direction: client dispatcher --------------------------------------------------
# One insertion covers both the sync GET_TENSOR callback and get_tensor_async: every GET response
# is received by the dispatcher into msg->output before the completion is signalled. The request
# struct (input) carries the tensor name and offset, so the line can be keyed like the SET ones.
DISPATCH_OLD = """                RPC_STATUS_ASSERT(status);
            } else {"""

DISPATCH_NEW = """                if (status && msg_ptr->output_size > 0 &&
                        (msg_ptr->cmd == RPC_CMD_GET_TENSOR || msg_ptr->cmd == RPC_CMD_GET_TENSOR_2D)) {
                    // TENSORHASH2: hash what the transport actually delivered into the caller buffer
                    const char * th_dir = "get";
                    const char * th_nm  = "?";
                    uint64_t     th_off = 0;
                    if (msg_ptr->cmd == RPC_CMD_GET_TENSOR && msg_ptr->input_size >= sizeof(rpc_msg_get_tensor_req)) {
                        const rpc_msg_get_tensor_req * th_rq = (const rpc_msg_get_tensor_req *) msg_ptr->input.get();
                        th_nm  = th_rq->tensor.name;
                        th_off = th_rq->offset;
                    } else if (msg_ptr->cmd == RPC_CMD_GET_TENSOR_2D && msg_ptr->input_size >= sizeof(rpc_msg_tensor_2d_req)) {
                        const rpc_msg_tensor_2d_req * th_rq = (const rpc_msg_tensor_2d_req *) msg_ptr->input.get();
                        th_nm  = th_rq->tensor.name;
                        th_off = th_rq->offset;
                        th_dir = "get2d";
                    }
                    fprintf(stderr, "TENSORHASH side=client dir=%s via=disp name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
                            th_dir, th_nm, th_off, msg_ptr->output_size,
                            fnv_hash((const uint8_t *) msg_ptr->output, msg_ptr->output_size));
                }
                RPC_STATUS_ASSERT(status);
            } else {"""

# ---- response direction: server -------------------------------------------------------------
SERVER_GET_OLD = """    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);"""

SERVER_GET_NEW = """    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    fprintf(stderr, "TENSORHASH side=server dir=get name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
            tensor->name, request.offset, request.size,
            fnv_hash(response.data(), request.size));"""

SERVER_GET2D_OLD = """    response.resize(request.size * request.n_copies, 0);
    ggml_backend_tensor_get_2d(tensor, response.data(), request.offset, request.size, request.n_copies, request.stride, request.size);"""

SERVER_GET2D_NEW = """    response.resize(request.size * request.n_copies, 0);
    ggml_backend_tensor_get_2d(tensor, response.data(), request.offset, request.size, request.n_copies, request.stride, request.size);
    fprintf(stderr, "TENSORHASH side=server dir=get2d name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
            tensor->name, request.offset, request.size * request.n_copies,
            fnv_hash(response.data(), request.size * request.n_copies));"""


def one(src: str, old: str, new: str, what: str) -> str:
    n = src.count(old)
    if n == 0:
        return src
    if n > 1:
        raise SystemExit(f"anchor {what!r} matched {n} times")
    return src.replace(old, new, 1)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    src = open(path, "r", encoding="utf-8").read()
    if MARK in src:
        print("nothing to do (already patched)")
        return 0
    if "TENSORHASH side=" not in src:
        raise SystemExit("round-8 SET observers not found: apply apply_rpc_tensorhash.py first")
    before = src
    steps = (
        (SET_SYNC_OLD, SET_SYNC_NEW, "client-set-sync-tag"),
        (SET_ASYNC_OLD, SET_ASYNC_NEW, "client-set-async-tag"),
        (SERVER_SET_OLD, SERVER_SET_NEW, "server-set-tag"),
        (SERVER_CACHE_OLD, SERVER_CACHE_NEW, "server-cache-tag"),
        (DISPATCH_OLD, DISPATCH_NEW, "client-get"),
        (SERVER_GET_OLD, SERVER_GET_NEW, "server-get"),
        (SERVER_GET2D_OLD, SERVER_GET2D_NEW, "server-get2d"),
    )
    missed = []
    for old, new, what in steps:
        got = one(src, old, new, what)
        if got == src:
            missed.append(what)
        src = got
    if missed:
        raise SystemExit("anchors not found: %s" % ", ".join(missed))
    if src == before:
        print("nothing to do (already patched)")
        return 0
    open(path, "w", encoding="utf-8", newline="\n").write(src)
    print("patched %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
