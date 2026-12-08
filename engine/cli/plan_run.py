"""engine-plan-run: which llama-server flags to use at a given context.

    python3 -m engine.cli.plan_run --ctx 131072
    python3 -m engine.cli.plan_run --ctx 131072 --slots 4
    python3 -m engine.cli.plan_run --ctx 262144 --json
    python3 -m engine.cli.plan_run --ctx 524288 --allow-output-change

Two layers, both measured:

* slots (S3, ADR-0024 / C, ADR-0027): how many slots to start and how much context each
  gets. The pool follows the request -- `--ctx 235885` gets one 256K slot, not two -- and
  more slots only come with `--slots N`. 4 x 128K and 2 x 256K keep the sampled ids;
  4 x 256K and 1 x 512K do not -- the first needs FA to fit at all, the second needs
  RoPE -- so both sit behind `--allow-output-change`.
* run knobs (S2, ADR-0023): batch, load mode, FA. `-ub 2048` and `-lm none` abort at
  117,914 tokens, so they are refused there.
"""
from __future__ import annotations

import argparse
import json
import sys

from engine.serve import planner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, help="context tokens one request needs")
    ap.add_argument("--slots", type=int, default=None,
                    help="run this many slots at once (default: size the pool to the one "
                         "request, i.e. 1 slot)")
    ap.add_argument("--allow-output-change", action="store_true",
                    help="permit RoPE (>256K) and -fa on, both of which change sampled ids")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    slots = planner.slot_plan(a.ctx, allow_output_change=a.allow_output_change,
                              slots=a.slots)
    if slots is None:
        msg = "no slot plan fits %d tokens" % a.ctx
        why = planner.slot_refusal(a.ctx)
        if why:
            msg += "; the larger plan was measured and refused -> " + why
        print(msg, file=sys.stderr if not a.json else sys.stdout)
        return 2
    if slots.rope and not a.allow_output_change:
        msg = ("%d tokens needs RoPE (>%d) and changes sampled ids; pass --allow-output-change"
               % (a.ctx, planner.MAX_CTX))
        print(msg, file=sys.stderr if not a.json else sys.stdout)
        return 2

    cfg = planner.recommend(a.ctx, allow_output_change=a.allow_output_change)
    run_flags = cfg.flags()
    if slots.fa != "off":
        # the slot plan owns -fa for this context; do not emit it twice
        run_flags = [f for i, f in enumerate(run_flags)
                     if not (f == "-fa" or (i and run_flags[i - 1] == "-fa"))]
    flags = slots.flags() + run_flags
    out = {
        "profile": planner.PROFILE_NAME,
        "ctx": a.ctx,
        "slots": slots.slots,
        "ctx_per_slot": slots.ctx_per_slot,
        "fa": slots.fa,
        "flags": flags,
        "expected_pp_tps": planner.expected_pp(cfg, a.ctx),
        "output_identical": not (cfg.changes_output() or slots.changes_output()),
        "problems": planner.problems(cfg, a.ctx, rope=slots.rope),
        "refusals": [{"rule": r, "ctx_from": c, "why": w} for r, c, w in planner.REFUSALS],
    }
    if a.json:
        print(json.dumps(out, indent=1, sort_keys=True))
    else:
        print(" ".join(flags))
        print("# %d slot(s) x %d tokens" % (slots.slots, slots.ctx_per_slot))
        if out["expected_pp_tps"]:
            print("# measured prefill at the nearest swept context: %.1f t/s" % out["expected_pp_tps"])
        if not out["output_identical"]:
            print("# changes sampled ids: RoPE beyond 256K and/or -fa on (S2/S3)")
        for r, c, w in planner.REFUSALS:
            print("# refused at ctx>=%d: %s (%s)" % (c, r, w))
    return 0 if not out["problems"] else 2


if __name__ == "__main__":
    sys.exit(main())




