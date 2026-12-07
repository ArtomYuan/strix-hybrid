"""engine-plan-run: which llama-server flags to use at a given context.

    python3 -m engine.cli.plan_run --ctx 131072
    python3 -m engine.cli.plan_run --ctx 131072 --allow-output-change --json

The table behind it is S2's measurement (ADR-0023, evidence `e3/s-line/s2/`): prefill was
swept over batch, load mode and FA at 7,300 and 117,914 tokens on one gfx1151. Anything the
sweep found to abort is refused here rather than left to be rediscovered at 128k.
"""
from __future__ import annotations

import argparse
import json
import sys

from engine.serve import planner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, help="context tokens the run will need")
    ap.add_argument("--allow-output-change", action="store_true",
                    help="permit -fa on, which is faster but changes sampled ids")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    cfg = planner.recommend(a.ctx, allow_output_change=a.allow_output_change)
    out = {
        "profile": planner.PROFILE_NAME,
        "ctx": a.ctx,
        "flags": cfg.flags(),
        "expected_pp_tps": planner.expected_pp(cfg, a.ctx),
        "output_identical": not cfg.changes_output(),
        "problems": planner.problems(cfg, a.ctx),
        "refusals": [{"rule": r, "ctx_from": c, "why": w} for r, c, w in planner.REFUSALS],
    }
    if a.json:
        print(json.dumps(out, indent=1, sort_keys=True))
    else:
        print(" ".join(cfg.flags()))
        if out["expected_pp_tps"]:
            print("# measured prefill at the nearest swept context: %.1f t/s" % out["expected_pp_tps"])
        if cfg.changes_output():
            print("# -fa on changes sampled ids (S2: first divergence at token 9-10 of 64)")
        for r, c, w in planner.REFUSALS:
            print("# refused at ctx>=%d: %s (%s)" % (c, r, w))
    return 0 if not out["problems"] else 2


if __name__ == "__main__":
    sys.exit(main())
