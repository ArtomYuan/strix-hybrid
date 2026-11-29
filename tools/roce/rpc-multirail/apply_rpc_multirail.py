#!/usr/bin/env python3
"""Splice the multirail blocks into a pristine ggml/src/ggml-rpc/transport.cpp.

Every anchor must appear exactly once; a miss aborts instead of producing a half-patched file.
Usage:  python apply_rpc_multirail.py <transport.cpp>  [--check]
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name: str) -> str:
    with open(os.path.join(HERE, name), "r", encoding="utf-8") as fh:
        return fh.read()


def once(src: str, needle: str, what: str) -> int:
    n = src.count(needle)
    if n != 1:
        raise SystemExit(f"anchor {what!r} matched {n} times (expected 1)")
    return src.index(needle)


def replace_between(src: str, start: str, end: str, body: str, what: str) -> str:
    i = once(src, start, what + "/start")
    j = src.index(end, i)
    j_end = j + len(end)
    return src[:i] + body + src[j_end:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)

    with open(a.target, "r", encoding="utf-8") as fh:
        src = fh.read()

    if "RDMA_CAP_RAIL2" in src:
        print("already patched, nothing to do")
        return 0

    b1 = read("block1.txt")
    b2 = read("block2.txt")
    b3 = read("block3.txt")

    # 1) capability constants, rdma_conn / rdma_frame / rail2 descriptor
    src = replace_between(
        src,
        "#ifdef GGML_RPC_RDMA\nstatic constexpr size_t RDMA_GID_SIZE = 16;",
        "#endif // GGML_RPC_RDMA && !GGML_RPC_RDMA_APPLE\n",
        b1,
        "block1",
    )

    # 2) per-impl declarations and members
    src = replace_between(
        src,
        "#ifdef GGML_RPC_RDMA\n    std::optional<rdma_gid_t> rdma_build_target_gid();",
        "#endif // GGML_RPC_RDMA\n    bool     use_rdma;",
        b2 + "    bool     use_rdma;",
        "block2",
    )

    # 3) the Linux RDMA implementation (probe / activate / poll / send / recv)
    src = replace_between(
        src,
        "#ifdef GGML_RPC_RDMA\n\n// Build a RoCE GID-shaped 16-byte target",
        "#endif // GGML_RPC_RDMA\n\nbool socket_t::impl::send_data(const void * data, size_t size) {",
        b3 + "\nbool socket_t::impl::send_data(const void * data, size_t size) {",
        "block3",
    )

    # 4) dispatch on framing in the two byte-stream entry points
    src = replace_between(
        src,
        "#elif defined(GGML_RPC_RDMA)\n    if (use_rdma) {\n        return rdma_send(data, size);\n    }",
        "#elif defined(GGML_RPC_RDMA)\n    if (use_rdma) {\n        return rdma_send(data, size);\n    }",
        "#elif defined(GGML_RPC_RDMA)\n    if (use_rdma) {\n"
        "        return framed ? framed_send(data, size) : rdma_send_raw(rdma.get(), data, size);\n    }",
        "send_data",
    )
    src = replace_between(
        src,
        "#elif defined(GGML_RPC_RDMA)\n    if (use_rdma) {\n        return rdma_recv(data, size);\n    }",
        "#elif defined(GGML_RPC_RDMA)\n    if (use_rdma) {\n        return rdma_recv(data, size);\n    }",
        "#elif defined(GGML_RPC_RDMA)\n    if (use_rdma) {\n"
        "        return framed ? framed_recv(data, size) : rdma_recv_raw(rdma.get(), data, size);\n    }",
        "recv_data",
    )

    # 5) advertise capabilities: framing always, rail 1 when probed
    src = replace_between(
        src,
        "#  else\n    rdma_local = {};\n    if (rdma_probe()) {",
        "        LOG_DBG2(\"[%s] RDMA probe failed, continuing with TCP\\n\", __func__);\n    }\n#  endif",
        "#  else\n"
        "    rdma_local = {};\n"
        "    if (rdma_probe()) {\n"
        "        rdma_probe_rail2();   // best effort: no second port just means one rail\n"
        "        rdma_caps rc = {};\n"
        "        rc.qpn = rdma_local.qpn;\n"
        "        rc.psn = (rdma_local.psn & RDMA_PSN_MASK) | RDMA_CAP_FRAME |\n"
        "                 (rdma2 ? RDMA_CAP_RAIL2 : 0u);\n"
        "        memcpy(rc.gid, rdma_local.gid, RDMA_GID_SIZE);\n"
        "        memcpy(local_caps, &rc, sizeof(rc));\n"
        "    } else {\n"
        "        rdma.reset();\n"
        "        rdma2.reset();\n"
        "        LOG_DBG2(\"[%s] RDMA probe failed, continuing with TCP\\n\", __func__);\n"
        "    }\n"
        "#  endif",
        "get_caps",
    )

    # 6) consume the peer's caps: mask the flags out of psn, then bring up the second rail
    src = replace_between(
        src,
        "#  ifdef GGML_RPC_RDMA_APPLE\n    bool activated = rdma->activate(remote_caps);",
        "        LOG_WARN(\"RDMA activate failed, staying on TCP\\n\");\n        rdma.reset();\n    }",
        "#  ifdef GGML_RPC_RDMA_APPLE\n"
        "    bool activated = rdma->activate(remote_caps);\n"
        "    if (activated) {\n"
        "        use_rdma = true;\n"
        "    } else {\n"
        "        LOG_WARN(\"RDMA activate failed, staying on TCP\\n\");\n"
        "        rdma.reset();\n"
        "    }\n"
        "#  else\n"
        "    rdma_caps rc = {};\n"
        "    memcpy(&rc, remote_caps, sizeof(rc));\n"
        "    const uint32_t remote_flags = rc.psn & ~RDMA_PSN_MASK;\n"
        "    const uint32_t remote_psn   = rc.psn & RDMA_PSN_MASK;\n"
        "    if (!rdma_activate(rdma.get(), rc.qpn, remote_psn, rc.gid)) {\n"
        "        LOG_WARN(\"RDMA activate failed, staying on TCP\\n\");\n"
        "        rdma.reset();\n"
        "        rdma2.reset();\n"
        "        return;\n"
        "    }\n"
        "    use_rdma = true;\n"
        "    framed   = (remote_flags & RDMA_CAP_FRAME) != 0;\n"
        "    if (!framed) {\n"
        "        LOG_INFO(\"peer speaks the unframed stream, single rail\\n\");\n"
        "        rdma2.reset();\n"
        "        return;\n"
        "    }\n"
        "    // The second rail only comes up when both sides probed one: the 24-byte descriptor\n"
        "    // exchange below is symmetric, so a one-sided rail would desync the stream.\n"
        "    if (rdma2 && !(remote_flags & RDMA_CAP_RAIL2)) {\n"
        "        LOG_INFO(\"peer has no second rail, staying on rail 0\\n\");\n"
        "        rdma2.reset();\n"
        "        return;\n"
        "    }\n"
        "    if (!rdma2) return;\n"
        "    {\n"
        "        rdma_rail2_desc mine = {};\n"
        "        rdma_rail2_desc peer = {};\n"
        "        mine.qpn = rdma_local2.qpn;\n"
        "        mine.psn = rdma_local2.psn & RDMA_PSN_MASK;\n"
        "        memcpy(mine.gid, rdma_local2.gid, RDMA_GID_SIZE);\n"
        "        // over TCP, not over rail 0: see ctl_send() for the measured 250-450 ms stall\n"
        "        // that an RDMA descriptor exchange costs while the peer's QP is still coming up\n"
        "        if (!ctl_send(fd, &mine, sizeof(mine)) ||\n"
        "            !ctl_recv(fd, &peer, sizeof(peer))) {\n"
        "            LOG_WARN(\"second rail descriptor exchange failed, staying on rail 0\\n\");\n"
        "            rdma2.reset();\n"
        "            return;\n"
        "        }\n"
        "        if (rdma_activate(rdma2.get(), peer.qpn, peer.psn & RDMA_PSN_MASK, peer.gid)) {\n"
        "            use_rail2 = true;\n"
        "            LOG_INFO(\"second rail active: rail1 qpn=%u <-> %u\\n\", rdma_local2.qpn, peer.qpn);\n"
        "        } else {\n"
        "            LOG_WARN(\"second rail activate failed, staying on rail 0\\n\");\n"
        "            rdma2.reset();\n"
        "        }\n"
        "    }\n"
        "#  endif",
        "update_caps",
    )

    # 7) report which transport actually carried the connection
    src = replace_between(
        src,
        "const char * socket_t::transport_name() const {\n    return pimpl->use_rdma ? \"RDMA\" : \"TCP\";\n}",
        "const char * socket_t::transport_name() const {\n    return pimpl->use_rdma ? \"RDMA\" : \"TCP\";\n}",
        "const char * socket_t::transport_name() const {\n"
        "    if (!pimpl->use_rdma) return \"TCP\";\n"
        "#if defined(GGML_RPC_RDMA) && !defined(GGML_RPC_RDMA_APPLE)\n"
        "    return pimpl->use_rail2 ? \"RDMA(2 rails)\" : \"RDMA(1 rail)\";\n"
        "#else\n"
        "    return \"RDMA\";\n"
        "#endif\n"
        "}",
        "transport_name",
    )

    # the update_caps early-out also has to drop the second rail
    src = src.replace(
        "        rdma.reset();\n        return;\n    }\n#  ifdef GGML_RPC_RDMA_APPLE\n    bool activated",
        "        rdma.reset();\n        rdma2.reset();\n        return;\n    }\n#  ifdef GGML_RPC_RDMA_APPLE\n    bool activated",
        1,
    )

    # 8) the second rail borrows the first rail's device objects, so it must be destroyed first
    dtor_old = "socket_t::impl::~impl() {\n#ifdef GGML_RPC_RDMA\n    rdma.reset();"
    src = replace_between(
        src,
        dtor_old,
        dtor_old,
        "socket_t::impl::~impl() {\n"
        "#ifdef GGML_RPC_RDMA\n"
        "#  ifndef GGML_RPC_RDMA_APPLE\n"
        "    rdma2.reset();   // borrows ctx/pd/ch from rail 0, so it has to be torn down first\n"
        "#  endif\n"
        "    rdma.reset();",
        "dtor",
    )

    if a.check:
        print("dry run ok, %d bytes -> %d bytes" % (len(src), len(src)))
        return 0

    with open(a.target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(src)
    print("patched %s: %d bytes, %d lines" % (a.target, len(src.encode()), src.count("\n") + 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
