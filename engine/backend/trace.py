"""Expert-routing trace: JSONL protocol v0, validator, stats, hotness sidecar.

Protocol (ADR-0015 附件 A), one routing decision per line:

    {"v":0,"layer":5,"token_pos":137,"top_k":8,
     "experts":[{"id":42,"w":0.21},{"id":7,"w":0.13}],"n_experts":64}

This module makes a real trace first-class: validate it, summarize it, and emit
a hotness map compatible with `engine.loader.gsq_rco.load_stats` ({"<unit uid>":
float}) so the cache/placement stack runs on MEASURED hotness with `trace_source`
reporting the trace file, never `synthetic:*`.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from engine.loader import gguf
from engine.loader.gsq_rco import units_of

PROTOCOL_VERSION = 0

# llama.cpp split-checkpoint naming: "<prefix>-00002-of-00004.gguf"
_SPLIT_NAME = re.compile(r"^(?P<pre>.*)-(?P<no>\d+)-of-(?P<tot>\d+)\.gguf$", re.IGNORECASE)


class TraceError(ValueError):
    pass


def resolve_shards(path: str) -> List[str]:
    """Every shard file of one (possibly split) checkpoint, in `split.no` order.

    ADR-0017 C2/C3: the first shard of a split checkpoint carries ONLY metadata
    (`split.tensors.count` = the whole model), so scanning that one file reports
    zero tensors and "no expert units" — which is what a real 4-shard checkpoint
    did to this module. Completeness is decided by the `split.*` arithmetic, not
    by a manifest: a missing sibling raises here instead of surfacing later as a
    confusing "no expert units".

    `path` may also be a comma-separated explicit list of shards.

    Note the off-by-one that is part of the format: the FILE names are 1-based
    (`-00001-of-00004.gguf`) while `split.no` inside the GGUF is 0-based. Deriving
    file names from `split.no` directly looks for a `-00000-of-...` that never
    exists — which is how this function first failed on a real 4-shard checkpoint.
    """
    if "," in path:
        return [p.strip() for p in path.split(",") if p.strip()]
    base = os.path.basename(path)
    m = _SPLIT_NAME.match(base)
    if not m:
        return [path]
    total = int(m.group("tot"))
    if total <= 1:
        return [path]
    width = len(m.group("no"))
    out = []
    for i in range(total):
        name = "%s-%0*d-of-%0*d.gguf" % (m.group("pre"), width, i + 1, width, total)
        p = os.path.join(os.path.dirname(path) or ".", name)
        if not os.path.exists(p):
            raise TraceError(
                "split checkpoint incomplete: shard %s is missing "
                "(split.count=%d); ADR-0017 C2 — a manifest listing fewer shards "
                "cannot prove completeness" % (name, total))
        out.append(p)
    return out


def _validate_obj(o: dict, lineno: int) -> Tuple[int, int, List[Tuple[int, float]], int]:
    if o.get("v") != PROTOCOL_VERSION:
        raise TraceError("line %d: unsupported protocol v=%r (expected %d)"
                         % (lineno, o.get("v"), PROTOCOL_VERSION))
    layer, tpos = o.get("layer"), o.get("token_pos")
    if not isinstance(layer, int) or not isinstance(tpos, int) or layer < 0 or tpos < 0:
        raise TraceError("line %d: layer/token_pos must be non-negative ints" % lineno)
    n = o.get("n_experts")
    exps = o.get("experts")
    if not isinstance(n, int) or n <= 0 or not isinstance(exps, list) or not exps:
        raise TraceError("line %d: n_experts/experts malformed" % lineno)
    pairs = []
    for e in exps:
        eid, w = e.get("id"), e.get("w", 1.0)
        if not isinstance(eid, int) or eid < 0 or eid >= n:
            raise TraceError("line %d: expert id %r out of range [0,%d)" % (lineno, eid, n))
        if not isinstance(w, (int, float)) or w < 0:
            raise TraceError("line %d: expert weight malformed" % lineno)
        pairs.append((eid, float(w)))
    k = o.get("top_k")
    if isinstance(k, int) and k != len(pairs):
        raise TraceError("line %d: top_k=%d but %d experts listed" % (lineno, k, len(pairs)))
    return layer, tpos, pairs, n


def read_trace(path: str, strict: bool = True) -> List[dict]:
    out = []
    opener = gzip.open if path.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for i, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            try:
                o = json.loads(raw)
            except json.JSONDecodeError as e:
                if strict:
                    raise TraceError("line %d: not JSON (%s)" % (i, e))
                continue
            _validate_obj(o, i)
            out.append(o)
    return out


def summarize(trace: List[dict]) -> Dict[str, object]:
    per_layer: Dict[int, Counter] = defaultdict(Counter)
    n_experts: Dict[int, int] = {}
    toks: Dict[int, set] = defaultdict(set)
    for o in trace:
        for e in o["experts"]:
            per_layer[o["layer"]][e["id"]] += 1
        n_experts[o["layer"]] = o["n_experts"]
        toks[o["layer"]].add(o["token_pos"])
    rows = []
    for layer in sorted(per_layer):
        cnt = per_layer[layer]
        total = sum(cnt.values())
        n = n_experts[layer]
        ranked = cnt.most_common()
        covered = 0
        q = 0
        for _eid, c in ranked:
            covered += c
            q += 1
            if covered >= 0.9 * total:
                break
        rows.append({"layer": layer, "routings": len(toks[layer]),
                     "expert_slots": total, "n_experts": n,
                     "distinct_used": len(cnt),
                     "top1_share": round(ranked[0][1] / total, 4) if total else 0.0,
                     "experts_for_90pct": q,
                     "top5": ranked[:5]})
    return {"lines": len(trace), "layers": len(per_layer), "per_layer": rows}


# ---- semantic sanity (not shape) -------------------------------------------
#
# `read_trace` proves a trace is well FORMED. It cannot prove the ids are a
# router's output. A capture that stamps every ubatch with a dealt deck -- each
# group of top_k rows using every expert exactly once -- passes every shape
# check, and the olMoE capture did exactly that for its whole prompt region
# (ADR-0015 addendum 2026-12-04, engine/README.md E2 note). These constants are
# calibrated on traces whose two regions are known to differ: real routing sits
# at ratio ~0.72 (olMoE generation) and repeats experts freely, a dealt deck sits
# at ratio 1.0-1.6 and never repeats one.
SANITY_PARTITION_FRAC = 0.05        # share of groups covering every expert at once
SANITY_ZERO_REPEAT_FRAC = 0.90      # share of multi-token groups with no repeat ...
SANITY_ZERO_REPEAT_MARGIN = 1.5     # ... against this multiple of the independent value
SANITY_MIN_ELIGIBLE = 8             # groups needed before either share is judged
SANITY_DISTINCT_RATIO_SUSPECT = 1.02
SANITY_EXPERTS_PER_TOPK = 8         # partition test needs n_experts <= 8*top_k


def _p_zero_repeat(slots: int, n_experts: int) -> float:
    """P(a group of `slots` draws from `n_experts` repeats no expert).

    Independent per-token routing is *more* concentrated than this, so the true
    value under a real router is lower -- the test errs toward not firing. It
    scales with the group: 16 slots out of 64 sit at 0.13, 40 slots at 0.02,
    and 16 slots out of 512 at 0.97, where the statistic simply has no power and
    the rule is switched off rather than pretending to judge.
    """
    if slots > n_experts:
        return 0.0
    logp = 0.0
    for j in range(slots):
        logp += math.log1p(-j / n_experts)
    return math.exp(logp)


def _sanity_groups(trace: List[dict]):
    """Group records into ubatches: by `step` when present, else by top_k runs.

    `step` is the honest grouping (one value per processed ubatch, added to the
    dump in round 23); without it the best available reconstruction is to cut
    each layer's rows into runs of top_k consecutive token_pos, which is what a
    ubatch of top_k tokens would look like and therefore a fair test.
    """
    use_step = bool(trace) and all("step" in o for o in trace)
    buckets: Dict[Tuple[int, object], List[dict]] = defaultdict(list)
    for o in trace:
        buckets[(o["layer"], o.get("step") if use_step else None)].append(o)
    groups = []
    for rows in buckets.values():
        rows.sort(key=lambda o: o["token_pos"])
        if use_step:
            groups.append(rows)
        else:
            k = len(rows[0]["experts"]) or 1
            for i in range(0, len(rows), k):
                groups.append(rows[i:i + k])
    return groups, ("step" if use_step else "position")


def routing_sanity(trace: List[dict]) -> Dict[str, object]:
    """Do the ids look like a router's, or like a dealt deck? Returns stats + verdict.

    Three independent signals, all reported whatever the verdict:

    - partition: share of groups whose union covers *every* expert. Independent
      per-token routing essentially never does this inside a small group.
    - zero repeat: among multi-token groups (more than one row's worth of slots),
      share that repeat no expert at all. Independently routed tokens repeat
      quite a lot; a dealt deck repeats nothing.
    - distinct ratio: pooled distinct/slots over multi-token groups, divided by
      the value expected if every slot were an independent uniform draw. One
      token's row is excluded from this because its ids are distinct by
      construction (top-k is a set), which would bias the ratio upward.

    Verdict: `defective` on either hard signal, `suspect` when the ratio exceeds
    its threshold, else `ok`. `reasons` names what tripped.
    """
    groups, grouping = _sanity_groups(trace)
    if not trace:
        return {"lines": 0, "layers": 0, "grouping": grouping, "groups": 0,
                "n_experts": 0, "top_k": 0, "partition_groups": 0,
                "partition_frac": 0.0, "multi_token_groups": 0,
                "zero_repeat_groups": 0, "zero_repeat_frac": 0.0,
                "multi_token_slots": 0, "expected_zero_repeat_frac": 0.0,
                "pooled_distinct_ratio": 0.0,
                "slots_per_layer_min": 0, "worst_max_over_min_per_layer": 0.0,
                "verdict": "empty", "reasons": []}
    partition = 0
    eligible = zero_repeat = 0
    slots_multi = 0
    distinct_multi = 0
    expected_multi = 0.0
    expected_p0 = 0.0
    per_layer: Dict[int, Counter] = defaultdict(Counter)
    for o in trace:
        for e in o["experts"]:
            per_layer[o["layer"]][e["id"]] += 1
    for rows in groups:
        n = rows[0]["n_experts"]
        k = len(rows[0]["experts"])
        ids = [e["id"] for o in rows for e in o["experts"]]
        d = len(set(ids))
        if d == n:
            partition += 1
        if len(ids) <= k:
            continue                      # one token: distinct by construction
        eligible += 1
        slots_multi += len(ids)
        distinct_multi += d
        expected_multi += n * (1.0 - (1.0 - 1.0 / n) ** len(ids))
        expected_p0 += _p_zero_repeat(len(ids), n)
        if d == len(ids):
            zero_repeat += 1
    n_experts = max((o["n_experts"] for o in trace), default=0)
    top_k = len(trace[0]["experts"]) if trace else 0
    flatness = 0.0
    for cnt in per_layer.values():
        if cnt:
            lo = min(cnt.values())
            hi = max(cnt.values())
            flatness = max(flatness, hi / lo if lo else float("inf"))
    ratio = (distinct_multi / expected_multi) if expected_multi else 0.0
    p0 = (expected_p0 / eligible) if eligible else 0.0
    part_frac = partition / len(groups) if groups else 0.0
    zero_frac = zero_repeat / eligible if eligible else 0.0
    zero_limit = max(SANITY_ZERO_REPEAT_FRAC, SANITY_ZERO_REPEAT_MARGIN * p0)
    reasons = []
    if groups and n_experts and n_experts <= SANITY_EXPERTS_PER_TOPK * top_k \
            and part_frac > SANITY_PARTITION_FRAC:
        reasons.append("partition: %.1f%% of groups cover all %d experts"
                       % (100.0 * part_frac, n_experts))
    if eligible >= SANITY_MIN_ELIGIBLE and zero_frac > zero_limit:
        reasons.append("zero-repeat: %.1f%% of %d multi-token groups repeat no expert "
                       "(independent routing would give %.1f%%)"
                       % (100.0 * zero_frac, eligible, 100.0 * p0))
    hard = bool(reasons)
    if not hard and ratio > SANITY_DISTINCT_RATIO_SUSPECT:
        reasons.append("distinct ratio %.3f > %.2f (independent-uniform = 1.0)"
                       % (ratio, SANITY_DISTINCT_RATIO_SUSPECT))
    verdict = "defective" if hard else ("suspect" if reasons else "ok")
    return {
        "lines": len(trace), "layers": len(per_layer), "grouping": grouping,
        "groups": len(groups), "n_experts": n_experts, "top_k": top_k,
        "partition_groups": partition, "partition_frac": round(part_frac, 4),
        "multi_token_groups": eligible, "zero_repeat_groups": zero_repeat,
        "zero_repeat_frac": round(zero_frac, 4),
        "multi_token_slots": slots_multi,
        "expected_zero_repeat_frac": round(p0, 4),
        "pooled_distinct_ratio": round(ratio, 4),
        "slots_per_layer_min": min((sum(c.values()) for c in per_layer.values()), default=0),
        "worst_max_over_min_per_layer": round(flatness, 3),
        "verdict": verdict, "reasons": reasons,
    }


def build_hotness(trace_path: str, gguf_path: str, weight_floor: float = 0.01
                  ) -> Tuple[Dict[str, float], Dict[str, object]]:
    """Trace + checkpoint -> {unit uid: hotness} load_stats-compatible map.

    Expert access counts are merged across a layer's projections (a hit on expert
    e of layer L makes e hot in up/gate/down alike) and normalized per layer so a
    chatty layer cannot drown a quiet one. Units that exist in the checkpoint but
    never appear in the trace keep the floor (they stay cacheable, just cold).
    """
    trace = read_trace(trace_path)
    shards = resolve_shards(gguf_path)
    files = [gguf.scan(s) for s in shards]
    declared = set()
    for f in files:
        v = f.kv.get("split.tensors.count")
        if isinstance(v, int):
            declared.add(v)
    have = sum(f.n_tensors for f in files)
    if len(declared) > 1:
        raise TraceError("shards disagree on split.tensors.count: %s (ADR-0017 C2)"
                         % sorted(declared))
    if declared:
        want = next(iter(declared))
        if have != want:
            raise TraceError(
                "split tensor arithmetic does not close: shards carry %d tensors, "
                "metadata declares %d (ADR-0017 C2)" % (have, want))
    ex_units = [u for f in files for u in units_of(f) if u.kind == "expert"]
    if not ex_units:
        raise TraceError("checkpoint %s has no expert units (%d shard(s) scanned)"
                         % (gguf_path, len(files)))
    per_layer: Dict[int, Counter] = defaultdict(Counter)
    n_experts_seen: Dict[int, set] = defaultdict(set)
    for o in trace:
        for e in o["experts"]:
            per_layer[o["layer"]][e["id"]] += 1
        n_experts_seen[o["layer"]].add(o["n_experts"])
    # checkpoint side: which expert ids exist per layer
    ck_layers: Dict[int, set] = defaultdict(set)
    ck_nexp: Dict[int, int] = {}
    for u in ex_units:
        if u.layer is None or u.expert_index is None:
            raise TraceError("expert unit %r lacks layer/expert metadata" % u.uid)
        ck_layers[u.layer].add(u.expert_index)
        if u.n_experts:
            ck_nexp[u.layer] = u.n_experts
    hot: Dict[str, float] = {}
    unknown_layers = sorted(set(per_layer) - set(ck_layers))
    for layer, cnt in per_layer.items():
        if layer not in ck_layers:
            continue
        total = sum(cnt.values()) or 1
        for u in (x for x in ex_units if x.layer == layer):
            c = cnt.get(u.expert_index, 0)
            hot[u.uid] = max(c / total, weight_floor)
    id_mismatch = 0
    for layer in per_layer:
        if layer in ck_layers:
            id_mismatch += sum(1 for eid in per_layer[layer]
                               if eid not in ck_layers[layer] and per_layer[layer][eid] > 0)
    stats = {
        "trace_source": "measured:%s" % os.path.basename(trace_path),
        "trace_path": trace_path,
        "checkpoint": gguf_path,
        "checkpoint_shards": [os.path.basename(s) for s in shards],
        "tensors_in_shards": have,
        "layers_traced": len(per_layer),
        "layers_in_checkpoint": len(ck_layers),
        "layers_traced_unknown_to_checkpoint": unknown_layers,
        "layers_in_checkpoint_without_trace": sorted(set(ck_layers) - set(per_layer)),
        "traced_expert_ids_unknown_to_checkpoint": id_mismatch,
    }
    return hot, stats
