#!/usr/bin/env python3
"""End-to-end payload integrity for the RPC data path: hash every SET_TENSOR payload on both ends.

Round 7 proved the multirail transport *runs* with a cable pulled out but never proved the bytes
were intact ("跑通 ≠ 无损", e3/STATE.md §8 round 7). This patch is observation only: the client
prints an FNV-1a hash of the buffer it hands to the transport, the server prints the hash of what
it actually received, and the two logs are compared as multisets of (name, offset, size, hash).

The server hashes the received chunks in arrival order with the same FNV-1a continuation
(`fnv_hash(buf, n, hash)`), so one line per SET_TENSOR covers all 16 MiB chunks -- the hash is
identical to hashing the whole payload in one go.

Baseline: the fork's working-tree ggml-rpc.cpp as deployed after round 7 (sha256 10a5b4be…, which
is git-HEAD 79c69f4 plus the fork's RPCDBG instrumentation plus this repo's apply_rpc_sizecheck.py).
Idempotent: safe to run repeatedly. Usage: python apply_rpc_tensorhash.py <ggml-rpc.cpp>
"""
from __future__ import annotations

import sys

# ---- client: synchronous set_tensor ---------------------------------------------------------
CLIENT_OLD = """    auto request = std::make_shared<rpc_msg_set_tensor_req>(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR, request, sizeof(*request), data, size, nullptr, 0);"""

CLIENT_NEW = """    if (data && size > 0) {
        fprintf(stderr, "TENSORHASH side=client name=%s off=%zu n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, fnv_hash((const uint8_t *) data, size));
    }
    auto request = std::make_shared<rpc_msg_set_tensor_req>(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR, request, sizeof(*request), data, size, nullptr, 0);"""

# ---- client: asynchronous set_tensor --------------------------------------------------------
ASYNC_OLD = """    // the caller may reuse data once this returns, so it is copied into the request
    rpc_writer writer(sizeof(rpc_msg_set_tensor_req) + size);"""

ASYNC_NEW = """    // the caller may reuse data once this returns, so it is copied into the request
    if (data && size > 0) {
        fprintf(stderr, "TENSORHASH side=client name=%s off=%zu n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, fnv_hash((const uint8_t *) data, size));
    }
    rpc_writer writer(sizeof(rpc_msg_set_tensor_req) + size);"""

# ---- server: chunked receive ----------------------------------------------------------------
SERVER_OLD = """    for (size_t done = 0; done < size; ) {
        const size_t n = std::min(size - done, chunk_size);
        if (!sock->recv_data(set_tensor_buf.data(), n)) {
            return false;
        }
        ggml_backend_tensor_set(tensor, set_tensor_buf.data(), offset + done, n);
        done += n;
    }
    return true;"""

SERVER_NEW = """    uint64_t th_hash = 0xcbf29ce484222325ULL;
    for (size_t done = 0; done < size; ) {
        const size_t n = std::min(size - done, chunk_size);
        if (!sock->recv_data(set_tensor_buf.data(), n)) {
            return false;
        }
        th_hash = fnv_hash(set_tensor_buf.data(), n, th_hash);
        ggml_backend_tensor_set(tensor, set_tensor_buf.data(), offset + done, n);
        done += n;
    }
    fprintf(stderr, "TENSORHASH side=server name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
            tensor->name, offset, size, th_hash);
    return true;"""

# ---- server: hash-cache path (only runs with `rpc-server -c`) --------------------------------
CACHE_OLD = """        uint64_t hash = fnv_hash(data.data(), size);"""

CACHE_NEW = """        uint64_t hash = fnv_hash(data.data(), size);
        fprintf(stderr, "TENSORHASH side=server name=%s off=%" PRIu64 " n=%zu fnv=%016" PRIx64 "\\n",
                tensor->name, offset, size, hash);"""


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
    if "TENSORHASH" in src:
        # the anchors survive patching (the log goes in front of them), so the marker is the guard
        print("nothing to do (already patched)")
        return 0
    before = src
    for old, new, what in (
        (CLIENT_OLD, CLIENT_NEW, "client-set"),
        (ASYNC_OLD, ASYNC_NEW, "client-async"),
        (SERVER_OLD, SERVER_NEW, "server-set"),
        (CACHE_OLD, CACHE_NEW, "server-cache"),
    ):
        src = one(src, old, new, what)
    if src == before:
        print("nothing to do (already patched)")
        return 0
    open(path, "w", encoding="utf-8", newline="\n").write(src)
    print("patched %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
