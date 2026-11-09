"""Placement Engine (E0/E1 core): bytes + hotness -> VRAM / RAM / SSD.

Rules, in this exact order, so the plan is auditable and reproducible:

  R1  attention, KV and norm units are mandatory in VRAM (they are on the
      critical path of every token). If they do not fit, the largest ones are
      demoted and a warning is recorded — the plan is still byte-exact.
  R2  the optional pool (experts, shared experts, embeddings, other) is ranked
      by benefit-per-byte: hotness / bytes, ties broken by smaller bytes first
      (ADR 0012: at a fixed budget, smaller experts mean more experts cached).
  R3  fill VRAM, then RAM, then SSD (spill). Nothing is dropped: total assigned
      bytes must equal total tensor bytes, that is the E0/E1 accounting gate.

Everything here is prior + arithmetic. Measured hit rates come later (E2/E4
gates); this module reports the *predicted* resident expert count and the
uniform-routing ceiling, clearly labelled as a prior.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from engine.loader.gsq_rco import KIND_MUST_VRAM, Unit

TIERS = ("VRAM", "RAM", "SSD")


@dataclass
class Budget:
    vram: int
    ram: int
    ssd: Optional[int] = None      # None = unlimited spill

    @staticmethod
    def gib(x: float) -> int:
        return int(x * (1 << 30))


@dataclass
class Row:
    unit: Unit
    tier: str
    score: float


@dataclass
class Plan:
    rows: List[Row] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def totals(self) -> Dict[str, int]:
        out = {t: 0 for t in TIERS}
        for r in self.rows:
            out[r.tier] += r.unit.bytes
        return out

    def counts(self) -> Dict[str, int]:
        out = {}
        for r in self.rows:
            out[(r.unit.kind, r.tier)] = out.get((r.unit.kind, r.tier), 0) + 1
        return out

    def expert_residency(self) -> Dict[str, float]:
        ex = [r for r in self.rows if r.unit.kind == "expert"]
        if not ex:
            return {"experts": 0}
        total = sum(r.unit.bytes for r in ex)
        resident = [r for r in ex if r.tier in ("VRAM", "RAM")]
        rb = sum(r.unit.bytes for r in resident)
        return {
            "experts": len(ex),
            "resident_experts_prior": len(resident),
            "expert_bytes_total": total,
            "expert_bytes_resident": rb,
            # uniform-routing ceiling, a prior not a measurement:
            "hit_rate_prior_by_count": len(resident) / len(ex),
            "hit_rate_prior_by_bytes": rb / total if total else 0.0,
        }

    def accounting_exact(self, expected_bytes: int) -> bool:
        return sum(r.unit.bytes for r in self.rows) == expected_bytes


def plan(units: Sequence[Unit], budget: Budget) -> Plan:
    p = Plan()
    left = {"VRAM": budget.vram, "RAM": budget.ram,
            "SSD": budget.ssd if budget.ssd is not None else (1 << 62)}

    must = [u for u in units if u.kind in KIND_MUST_VRAM]
    must.sort(key=lambda u: (-u.hotness / max(u.bytes, 1), u.bytes))
    demoted = []
    for u in must:
        if u.bytes <= left["VRAM"]:
            left["VRAM"] -= u.bytes
            p.rows.append(Row(unit=u, tier="VRAM", score=u.hotness / max(u.bytes, 1)))
        else:
            demoted.append(u)
    if demoted:
        p.warnings.append(
            "mandatory units do not fit VRAM: %d unit(s), %d byte(s); demoted by R1"
            % (len(demoted), sum(u.bytes for u in demoted)))
        for u in demoted:
            tier = next((t for t in TIERS if u.bytes <= left[t]), "SSD")
            left[tier] -= u.bytes
            p.rows.append(Row(unit=u, tier=tier, score=u.hotness / max(u.bytes, 1)))

    opt = [u for u in units if u.kind not in KIND_MUST_VRAM]
    opt.sort(key=lambda u: (-(u.hotness / max(u.bytes, 1)), u.bytes, u.uid))
    for u in opt:
        tier = next((t for t in TIERS if u.bytes <= left[t]), "SSD")
        left[tier] -= u.bytes
        p.rows.append(Row(unit=u, tier=tier, score=u.hotness / max(u.bytes, 1)))
    p.rows.sort(key=lambda r: (-r.score, r.unit.uid))
    return p


def report(p: Plan, expected_bytes: int) -> Dict[str, object]:
    t = p.totals()
    out = {
        "tiers": t,
        "tiers_GiB": {k: round(v / (1 << 30), 3) for k, v in t.items()},
        "units": len(p.rows),
        "counts_by_kind_tier": {"%s/%s" % k: v for k, v in p.counts().items()},
        "experts": p.expert_residency(),
        "sum_assigned": sum(t.values()),
        "accounting_exact": p.accounting_exact(expected_bytes),
        "expected_bytes": expected_bytes,
        "warnings": p.warnings,
    }
    return out
