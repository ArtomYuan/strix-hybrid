"""trace-check CLI: does this trace's ids actually look like router output?

    python3 -m engine.cli.trace_check TRACE.jsonl [--strict] [--json out.json]

`read_trace` already validates shape (protocol version, ranges, top_k). This
command adds the semantic question that shape cannot answer: inside one ubatch,
do different tokens pick the same experts at all? Real routing does; a dealt
deck -- every group of top_k rows using every expert exactly once -- does not,
and such a capture passes every shape check.

Exit codes: 0 ok, 1 --strict and the trace is defective or suspect, 2 usage or
unreadable input (a malformed trace raises TraceError).
"""
from __future__ import annotations

import argparse
import json

from engine.backend.trace import TraceError, read_trace, routing_sanity


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="engine.cli.trace_check")
    ap.add_argument("trace")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 unless the verdict is ok")
    ap.add_argument("--json", dest="json_out", default=None)
    a = ap.parse_args(argv)

    try:
        trace = read_trace(a.trace)
    except (TraceError, OSError) as e:
        print("cannot read %s: %s" % (a.trace, e))
        return 2
    if not trace:
        print("empty trace: %s" % a.trace)
        return 2

    s = routing_sanity(trace)
    print("trace=%s" % a.trace)
    print("  lines=%d layers=%d grouping=%s groups=%d top_k=%d n_experts=%d"
          % (s["lines"], s["layers"], s["grouping"], s["groups"], s["top_k"], s["n_experts"]))
    print("  partition      %d/%d groups cover every expert (%.2f%%)"
          % (s["partition_groups"], s["groups"], 100.0 * s["partition_frac"]))
    print("  zero repeat    %d/%d multi-token groups repeat no expert (%.2f%%, independent routing %.2f%%), %d slots"
          % (s["zero_repeat_groups"], s["multi_token_groups"],
             100.0 * s["zero_repeat_frac"], 100.0 * s["expected_zero_repeat_frac"],
             s["multi_token_slots"]))
    print("  distinct ratio %.3f  (1.0 = independent uniform; real routing < 1)"
          % s["pooled_distinct_ratio"])
    print("  flatness       worst per-layer max/min = %.2f" % s["worst_max_over_min_per_layer"])
    print("  VERDICT        %s" % s["verdict"])
    for r in s["reasons"]:
        print("    - %s" % r)

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=1)
        print("  json -> %s" % a.json_out)

    if a.strict and s["verdict"] != "ok":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
