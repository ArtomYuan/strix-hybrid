"""Expert cache simulator (E1): LRU tiering with measured counters.

plan.py answers "where should bytes sit at load time". This module answers the
E1 question — what actually happens at a fixed byte budget under an access
sequence — and makes it measurable: hits, misses, evictions, promotions and a
hit rate on a byte basis, not a unit count.

Trace honesty (lab rule: numbers without a stated methodology are unverified):
every CacheStats carries `trace_source`. A trace from a real router and a
synthetic generator are never conflated in the report.
"""
from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from engine.loader.gsq_rco import Unit


@dataclass
class CacheStats:
    budget: int
    trace_len: int
    trace_source: str
    hits: int = 0
    misses: int = 0
    oversize_misses: int = 0      # units bigger than the whole budget
    evictions: int = 0
    promotions: int = 0           # re-admissions of previously evicted units
    resident_peak_bytes: int = 0
    resident_end_bytes: int = 0
    resident_end_units: int = 0
    unique_units: int = 0
    cacheable_bytes_total: int = 0
    bytes_requested: int = 0
    bytes_hit: int = 0

    def hit_rate_units(self) -> float:
        return self.hits / self.trace_len if self.trace_len else 0.0

    def hit_rate_bytes(self) -> float:
        return self.bytes_hit / self.bytes_requested if self.bytes_requested else 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "budget_bytes": self.budget,
            "trace_len": self.trace_len,
            "trace_source": self.trace_source,
            "hits": self.hits, "misses": self.misses,
            "oversize_misses": self.oversize_misses,
            "evictions": self.evictions, "promotions": self.promotions,
            "hit_rate_units": round(self.hit_rate_units(), 4),
            "hit_rate_bytes": round(self.hit_rate_bytes(), 4),
            "resident_peak_bytes": self.resident_peak_bytes,
            "resident_end_bytes": self.resident_end_bytes,
            "resident_end_units": self.resident_end_units,
            "unique_units": self.unique_units,
            "cacheable_bytes_total": self.cacheable_bytes_total,
        }


class ExpertCache:
    """LRU byte-budget cache over Units.

    Semantics pinned by invariants (all asserted in tests):
      I1  resident bytes never exceed the budget after each access;
      I2  hits + misses == trace length;
      I3  a unit larger than the budget never becomes resident;
      I4  a promotion is exactly a miss on a unit that had been evicted before.
    """

    def __init__(self, budget: int, units: Iterable[Unit]):
        if budget <= 0:
            raise ValueError("budget must be positive")
        self.budget = budget
        self._units = {u.uid: u for u in units}
        self._resident: "OrderedDict[str, int]" = OrderedDict()   # uid -> bytes, MRU at end
        self._resident_bytes = 0
        self._evicted_once = set()

    def resident(self) -> List[str]:
        return list(self._resident.keys())

    def resident_bytes(self) -> int:
        return self._resident_bytes

    def access(self, uid: str, stats: CacheStats) -> None:
        u = self._units.get(uid)
        if u is None:
            raise KeyError(f"trace references unknown unit {uid!r}")
        stats.bytes_requested += u.bytes
        if uid in self._resident:
            stats.hits += 1
            stats.bytes_hit += u.bytes
            self._resident.move_to_end(uid)
            return
        stats.misses += 1
        if u.bytes > self.budget:
            stats.oversize_misses += 1
            return
        if uid in self._evicted_once:
            stats.promotions += 1
        self._resident[uid] = u.bytes
        self._resident_bytes += u.bytes
        while self._resident_bytes > self.budget:
            _ev_uid, ev_bytes = self._resident.popitem(last=False)
            self._resident_bytes -= ev_bytes
            self._evicted_once.add(_ev_uid)
            stats.evictions += 1
        stats.resident_peak_bytes = max(stats.resident_peak_bytes, self._resident_bytes)


def run_trace(cache: ExpertCache, trace: Sequence[str], trace_source: str) -> CacheStats:
    st = CacheStats(budget=cache.budget, trace_len=len(trace), trace_source=trace_source,
                    unique_units=len(set(trace)),
                    cacheable_bytes_total=sum(u.bytes for u in cache._units.values()))
    for uid in trace:
        cache.access(uid, st)
    st.resident_end_bytes = cache.resident_bytes()
    st.resident_end_units = len(cache.resident())
    return st


# ---- trace generators (synthetic, always labelled as such) ----

def trace_zipf(units: Sequence[Unit], length: int, s: float = 1.0, seed: int = 42) -> List[str]:
    """Zipf-distributed expert accesses: the standard 'a few experts are hot' prior."""
    rng = random.Random(seed)
    ids = [u.uid for u in units]
    w = [1.0 / (i + 1) ** s for i in range(len(ids))]
    return rng.choices(ids, weights=w, k=length)


def trace_uniform(units: Sequence[Unit], length: int, seed: int = 42) -> List[str]:
    rng = random.Random(seed)
    return [rng.choice([u.uid for u in units]) for _ in range(length)]


def trace_hotset(units: Sequence[Unit], length: int, hot_frac: float = 0.2,
                 hot_weight: float = 0.9, seed: int = 42) -> List[str]:
    """hot_frac of the units receive hot_weight of all accesses — the MoE-loop prior."""
    rng = random.Random(seed)
    ids = sorted(u.uid for u in units)
    n_hot = max(1, int(len(ids) * hot_frac))
    hot, cold = ids[:n_hot], ids[n_hot:]
    out = []
    for _ in range(length):
        pool = hot if rng.random() < hot_weight else (cold or hot)
        out.append(rng.choice(pool))
    return out


def budget_sweep(units: Sequence[Unit], trace: List[str], trace_source: str,
                 budgets: Iterable[int]) -> List[Dict[str, object]]:
    rows = []
    for b in budgets:
        st = run_trace(ExpertCache(b, units), trace, trace_source)
        rows.append(st.as_dict())
    return rows
