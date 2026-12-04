"""trace-stats CLI: measured routing -> hotness sidecar + profile report.

    python3 -m engine.cli.trace_stats TRACE.jsonl MODEL.gguf
            [--json hot.json] [--md profile.md]

hot.json is directly usable as `engine.cli.scan_gguf --stats` /
`gsq_rco.load_stats` input; every report row carries `trace_source=measured:<file>`.
"""
from __future__ import annotations

import argparse
import json

from engine.backend.trace import build_hotness, read_trace, routing_sanity, summarize


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="engine.cli.trace_stats")
    ap.add_argument("trace")
    ap.add_argument("model")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--md", dest="md_out", default=None)
    a = ap.parse_args(argv)

    trace = read_trace(a.trace)
    sanity = routing_sanity(trace)
    if sanity["verdict"] != "ok":
        print("WARN trace_check: verdict=%s -- %s"
              % (sanity["verdict"], "; ".join(sanity["reasons"]) or "see engine.cli.trace_check"))
    s = summarize(trace)
    hot, hstats = build_hotness(a.trace, a.model)
    print("trace_source=%s  lines=%d  layers=%d" % (hstats["trace_source"], s["lines"], s["layers"]))
    for r in s["per_layer"]:
        print("  layer %2d: routings=%-6d slots=%-7d used=%-3d top1=%-6.3f 90%%@%d experts  top5=%s"
              % (r["layer"], r["routings"], r["expert_slots"], r["distinct_used"],
                 r["top1_share"], r["experts_for_90pct"], r["top5"]))
    for k in ("layers_traced_unknown_to_checkpoint", "layers_in_checkpoint_without_trace",
              "traced_expert_ids_unknown_to_checkpoint"):
        if hstats[k]:
            print("  WARN %s: %s" % (k, hstats[k]))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"hotness": hot, "stats": hstats, "profile": s}, fh,
                      ensure_ascii=False, indent=1)
        print("json -> %s (%d unit weights)" % (a.json_out, len(hot)))
    if a.md_out:
        L = ["# routing profile — `%s` × `%s`" % (a.trace.rsplit("/", 1)[-1],
                                                  a.model.rsplit("/", 1)[-1]),
             "", "trace_source: `%s`（measured）" % hstats["trace_source"], "",
             "| layer | routings | expert slots | 用到 | top1 占比 | 90% 覆盖所需专家数 | top5 |",
             "|--:|--:|--:|--:|--:|--:|:--|"]
        for r in s["per_layer"]:
            L.append("| %d | %d | %d | %d | %.3f | %d | %s |" %
                     (r["layer"], r["routings"], r["expert_slots"], r["distinct_used"],
                      r["top1_share"], r["experts_for_90pct"],
                      ", ".join("%d×%d" % (e, c) for e, c in r["top5"])))
        with open(a.md_out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        print("md   -> %s" % a.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
