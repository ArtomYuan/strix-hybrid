#!/usr/bin/env python3
"""Give the RPC client a reason when a command fails, instead of a bare GGML_ABORT.

Three silent `return false` sites in `send_rpc_cmd` plus the two dispatch sites in
`rpc_dispatcher::work` turn any transport problem into "Remote RPC server crashed or returned
malformed response", which is what cost a debugging cycle on 2026-11-30.

Idempotent: safe to run repeatedly. Usage: python apply_rpc_sizecheck.py <ggml-rpc.cpp>
"""
from __future__ import annotations

import sys

SIZE_OLD = """    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }"""

SIZE_HEAD = """    uint64_t out_size = 0;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        LOG_ERROR("[%s] failed to read the response size for %s (transport: %s)\\n",
                  __func__, rpc_cmd_name(cmd), sock->transport_name());
        return false;
    }
    if (out_size != output_size) {
        LOG_ERROR("[%s] response size mismatch for %s: got %zu, expected %zu (transport: %s)\\n",
                  __func__, rpc_cmd_name(cmd), (size_t) out_size, output_size, sock->transport_name());
        return false;
    }"""

BODY_OLD = """    if (!sock->recv_data(output, output_size)) {
        return false;
    }"""
BODY_NEW = """    if (!sock->recv_data(output, output_size)) {
        LOG_ERROR("[%s] failed to read the %zu-byte %s response (transport: %s)\\n",
                  __func__, output_size, rpc_cmd_name(cmd), sock->transport_name());
        return false;
    }"""

WORK_OLD = """            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                RPC_STATUS_ASSERT(status);
            } else {
                bool status = send_rpc_cmd_payload(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->payload, msg_ptr->payload_size);
                RPC_STATUS_ASSERT(status);
            }"""

WORK_NEW = """            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                if (!status) {
                    LOG_ERROR("[%s] command %s failed (in: %s, out: %s, transport: %s)\\n", __func__,
                              rpc_cmd_name(msg_ptr->cmd),
                              rpc_log_format_size(msg_ptr->input_size).c_str(),
                              rpc_log_format_size(msg_ptr->output_size).c_str(),
                              sock->transport_name());
                }
                RPC_STATUS_ASSERT(status);
            } else {
                bool status = send_rpc_cmd_payload(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->payload, msg_ptr->payload_size);
                if (!status) {
                    LOG_ERROR("[%s] command %s failed (in: %s, payload: %s, transport: %s)\\n", __func__,
                              rpc_cmd_name(msg_ptr->cmd),
                              rpc_log_format_size(msg_ptr->input_size).c_str(),
                              rpc_log_format_size(msg_ptr->payload_size).c_str(),
                              sock->transport_name());
                }
                RPC_STATUS_ASSERT(status);
            }"""


def one(src: str, old: str, new: str, what: str) -> str:
    n = src.count(old)
    if n == 0:
        return src
    if n > 1:
        raise SystemExit(f"anchor {what!r} matched {n} times")
    return src.replace(old, new, 1)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    src = open(path, "r", encoding="utf-8").read()
    before = src
    src = one(src, SIZE_OLD, SIZE_HEAD, "size")
    src = one(src, BODY_OLD, BODY_NEW, "body")
    src = one(src, WORK_OLD, WORK_NEW, "work")
    if src == before:
        print("nothing to do (already patched)")
        return 0
    open(path, "w", encoding="utf-8", newline="\n").write(src)
    print("patched %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
