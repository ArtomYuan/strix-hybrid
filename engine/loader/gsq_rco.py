"""GSQ-RCO view over a GGUF file: the scheduling units.

ADR 0010 — the per-tensor quantization type and byte size are inputs to the
Placement Engine, not loader trivia.

ADR 0012 — the unit of EP sharding is the *expert*, so a bulk 3-D expert tensor
(`ne[2] == n_experts`, contiguous slabs in ggml order) is sliced into one unit
per expert without touching the payload. That is what makes zero-communication
expert sharding possible: a shard is a byte range in the file.

Hotness is a prior, never a measurement: it comes from a stats sidecar when one
is given, otherwise from the documented defaults below. Numbers reported by
this module are byte accounting plus an explicit prior; they are labelled so a
reader cannot mistake the prior for a measured hit rate.
"""
from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .gguf import GGUFFile, Tensor
from .quanttypes import row_size, tensor_nbytes

# kinds, in the order the Placement Engine reads them
KIND_MUST_VRAM = ("attention", "kv", "norm")
KIND_OPTIONAL = ("expert", "shared", "embedding", "other")
KINDS = KIND_MUST_VRAM + KIND_OPTIONAL

# Name tokens, checked in this order: `attn_qkv` must be attention, `attn_kv_a`
# must be kv, so the kv tokens are tested explicitly before the attention ones.
KV_TOKENS = ("kv_a", "kv_b", "kv_norm", "k_pe", "k_nope", ".kv.", "_kv_", ".kv_")
ATTN_TOKENS = ("attn", "qkv", "mla", ".wo.", "_wo.", "q_a", "q_b")


@dataclass
class Unit:
    uid: str                      # stable id: "<tensor name>[#expert i]"
    kind: str
    bytes: int
    type: str                     # quant type name
    type_id: int
    dims: Tuple[int, ...]
    offset: int                   # relative to data_start
    tensor: str                   # source tensor name
    expert_index: Optional[int] = None
    n_experts: Optional[int] = None
    layer: Optional[int] = None
    hotness: float = 1.0          # prior, not a measurement
    aligned: bool = True          # slab start honours general.alignment

    @property
    def bytes_per_element(self) -> float:
        n = 1
        for d in self.dims:
            n *= d
        return self.bytes / n if n else 0.0


def _layer_of(name: str) -> Optional[int]:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "blk" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def classify(name: str) -> Tuple[str, Optional[int], Optional[int]]:
    """Return (kind, n_experts_bulk, expert_index) from a tensor name.

    Patterns follow the llama.cpp/MOE naming the GGUF ecosystem uses; anything
    unrecognised falls back to `other` rather than guessing.
    """
    n = name.lower()
    expert_idx = None
    m = n.split(".experts.")
    if len(m) > 1 and m[1].split(".")[0].isdigit():
        expert_idx = int(m[1].split(".")[0])
    # norm/bias first: real GGUF names them `blk.N.attn_norm.weight`, which would
    # otherwise be mis-read as attention by the substring test below.
    if "norm" in n or n.endswith(".bias"):
        return "norm", None, expert_idx
    if "kv" in n and any(t in n for t in KV_TOKENS):
        return "kv", None, expert_idx
    if any(t in n for t in ATTN_TOKENS):
        return "attention", None, expert_idx
    if "exps" in n or "experts" in n:
        return "expert", None, expert_idx
    if "shexp" in n or ("ffn" in n and "exp" not in n):
        return "shared", None, expert_idx
    if "token_embd" in n or "output" in n or "embed" in n:
        return "embedding", None, expert_idx
    return "other", None, expert_idx


def slab_bytes_per_expert(t: Tensor) -> Optional[int]:
    """Bytes of one expert slab for a bulk 3-D expert tensor, else None.

    ggml stores a 3-D tensor as contiguous slabs of ne[2]; a slab is exactly
    row_size(ne0) * ne1 bytes for the tensor's quant type.
    """
    if len(t.dims) != 3:
        return None
    n_exp = t.dims[2]
    if n_exp < 2:
        return None
    per = row_size(t.type_id, t.dims[0]) * t.dims[1]
    if per * n_exp != t.nbytes:
        return None
    return per


def units_of(f: GGUFFile, stats: Optional[Dict[str, float]] = None) -> List[Unit]:
    """Expand a GGUF file into placement units (experts split out)."""
    stats = stats or {}
    out: List[Unit] = []
    for t in f.tensors:
        kind, _bulk, idx_in_name = classify(t.name)
        layer = _layer_of(t.name)
        per = slab_bytes_per_expert(t) if kind == "expert" else None
        if per:
            n_exp = t.dims[2]
            for i in range(n_exp):
                off = t.offset + i * per
                uid = "%s#expert%d" % (t.name, i)
                out.append(Unit(uid=uid, kind="expert", bytes=per, type=t.type,
                                type_id=t.type_id, dims=(t.dims[0], t.dims[1]),
                                offset=off, tensor=t.name, expert_index=i,
                                n_experts=n_exp, layer=layer,
                                hotness=stats.get(uid, stats.get(t.name, 1.0)),
                                aligned=(off % f.alignment == 0)))
        else:
            uid = t.name
            out.append(Unit(uid=uid, kind=kind, bytes=t.nbytes, type=t.type,
                            type_id=t.type_id, dims=tuple(t.dims), offset=t.offset,
                            tensor=t.name, expert_index=idx_in_name, layer=layer,
                            hotness=stats.get(uid, 1.0)))
    return out


def load_stats(path: Optional[str]) -> Dict[str, float]:
    """Hotness sidecar: {"<unit uid or tensor name>": accesses_per_request}."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    return {str(k): float(v) for k, v in d.items()}


def non_uniformity(units: Iterable[Unit]) -> Dict[str, object]:
    """The GSQ-RCO signal, in bytes: how different the experts actually are."""
    ex = [u for u in units if u.kind == "expert"]
    if not ex:
        return {"experts": 0}
    sizes = sorted(u.bytes for u in ex)
    types = {}
    for u in ex:
        types[u.type] = types.get(u.type, 0) + 1
    return {
        "experts": len(ex),
        "expert_bytes_total": sum(sizes),
        "distinct_types": len(types),
        "types": types,
        "min_bytes": sizes[0],
        "median_bytes": statistics.median(sizes),
        "max_bytes": sizes[-1],
        "spread_ratio": (sizes[-1] / sizes[0]) if sizes[0] else float("inf"),
        "bytes_per_element_min": min(u.bytes_per_element for u in ex),
        "bytes_per_element_max": max(u.bytes_per_element for u in ex),
    }
