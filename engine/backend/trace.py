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

import json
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
    with open(path, "r", encoding="utf-8") as fh:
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
