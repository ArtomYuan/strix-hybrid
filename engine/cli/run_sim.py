"""run-sim: expert-cache budget sweep over real checkpoints (E1 measurement).

    python3 -m engine.cli.run_sim A.gguf [B.gguf ...]
            [--budgets 0.125,0.25,0.5,1,2]  (GiB)
            [--trace zipf|uniform|hotset] [--length 4000] [--seed 13]
            [--zipf-s 1.0] [--hot-frac 0.2 --hot-weight 0.9]
            [--json sim.json] [--md sim.md]

When two or more files are given they are treated as the SAME model at different
quantisations: the access trace is generated once from unit INDEX (identical
shape on every file, same seed), and the only variable is bytes per expert.
That is the A/B that answers the lab's low-bit claim as an engineering number
(ROADMAP E1/E2 gate language).

Every reported row carries its `trace_source`; synthetic traces are labelled as
such. No row here is presented as a measured router hit rate.
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from engine.core.placement.cache import CacheStats, ExpertCache, run_trace
from engine.loader import gguf
from engine.loader.gsq_rco import non_uniformity, units_of

GiB = 1 << 30


def _expert_units(f: gguf.GGUFFile):
    return [u for u in units_of(f) if u.kind == "expert"]


def _make_trace(kind: str, n: int, length: int, a: argparse.Namespace):
    rng = random.Random(a.seed)
    ids = list(range(n))
    if kind == "uniform":
        return [rng.choice(ids) for _ in range(length)]
    if kind == "zipf":
        w = [1.0 / (i + 1) ** a.zipf_s for i in range(n)]
        return rng.choices(ids, weights=w, k=length)
    if kind == "hotset":
        hot_n = max(1, int(n * a.hot_frac))
        hot, cold = ids[:hot_n], ids[hot_n:]
        out = []
        for _ in range(length):
            pool = hot if rng.random() < a.hot_weight else (cold or hot)
            out.append(rng.choice(pool))
        return out
    raise SystemExit("unknown --trace %r" % kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="engine.cli.run_sim")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--budgets", default="0.125,0.25,0.5,1,2", help="comma GiB list")
    ap.add_argument("--trace", default="zipf", choices=("zipf", "uniform", "hotset"))
    ap.add_argument("--length", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--zipf-s", type=float, default=1.0)
    ap.add_argument("--hot-frac", type=float, default=0.2)
    ap.add_argument("--hot-weight", type=float, default=0.9)
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--md", dest="md_out", default=None)
    a = ap.parse_args(argv)

    files = []
    for p in a.models:
        try:
            f = gguf.scan(p)
        except (gguf.GGUFError, Exception) as e:
            print("SKIP %s: %s" % (p, e), file=sys.stderr)
            return 2
        fails = gguf.gate(f)
        if fails:
            print("GATE FAIL %s: %s" % (p, "; ".join(fails)), file=sys.stderr)
            return 1
        ex = _expert_units(f)
        if not ex:
            print("SKIP %s: no expert units (not a MoE checkpoint?)" % p, file=sys.stderr)
            return 2
        files.append((p, f, ex))

    budgets = [int(float(x) * GiB) for x in a.budgets.split(",")]
    base_trace = _make_trace(a.trace, len(files[0][2]), a.length, a)
    src = "synthetic:%s(len=%d,seed=%d,s=%.2f,hot=%.2f/%.2f)" % (
        a.trace, a.length, a.seed, a.zipf_s, a.hot_frac, a.hot_weight)
    rows = []
    for p, f, ex in files:
        trace = [ex[i].uid for i in base_trace]
        for b in budgets:
            st = run_trace(ExpertCache(b, ex), trace, src)
            d = st.as_dict()
            d["file"] = p
            d["experts"] = len(ex)
            d["expert_bytes_total"] = sum(u.bytes for u in ex)
            d["budget_gib"] = round(b / GiB, 3)
            d["resident_cover_units"] = round(st.resident_end_units / len(ex), 4)
            d["resident_cover_bytes"] = round(st.resident_end_bytes / d["expert_bytes_total"], 4)
            rows.append(d)

    print("trace: %s" % src)
    for p, f, ex in files:
        nu = non_uniformity(ex)
        print("model %s: experts=%d slab_bytes_total=%s types=%s min=%s max=%s"
              % (p, nu["experts"], nu["expert_bytes_total"], nu["distinct_types"],
                 nu["min_bytes"], nu["max_bytes"]))
    print("%-14s %6s %8s %8s %8s %9s %8s %8s" %
          ("file(budget)", "GiB", "resid_u", "resid%u", "hit%u", "hit%bytes", "evict", "promo"))
    for d in rows:
        name = d["file"].rsplit("/", 1)[-1][:14]
        print("%-14s %6.3f %8d %8.4f %8.4f %9.4f %8d %8d" %
              (name, d["budget_gib"], d["resident_end_units"], d["resident_cover_units"],
               d["hit_rate_units"], d["hit_rate_bytes"], d["evictions"], d["promotions"]))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"trace_source": src, "rows": rows}, fh, ensure_ascii=False, indent=1)
        print("json -> %s" % a.json_out)
    if a.md_out:
        L = ["# E1 预算扫描", "", "trace: `%s`（合成，未接真路由器；口径已标注）" % src, ""]
        L += ["| 文件 | 预算 GiB | 常驻专家 | 覆盖(数量) | 命中率(次数) | 命中率(字节) | 驱逐 | 提升 |",
              "|:--|--:|--:|--:|--:|--:|--:|--:|"]
        for d in rows:
            L.append("| `%s` | %.3f | %d | %.2f%% | %.2f%% | %.2f%% | %d | %d |" % (
                d["file"].rsplit("/", 1)[-1], d["budget_gib"], d["resident_end_units"],
                100 * d["resident_cover_units"], 100 * d["hit_rate_units"],
                100 * d["hit_rate_bytes"], d["evictions"], d["promotions"]))
        with open(a.md_out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        print("md   -> %s" % a.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
