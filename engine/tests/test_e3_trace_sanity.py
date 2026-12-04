"""Semantic sanity of a trace: is the id stream router output or a dealt deck?

`read_trace` validates shape. These tests cover the invariants that catch a
capture whose ids are a permutation dealt across a ubatch -- which passes every
shape check. Calibration and the case that motivated it: ADR-0015 addendum
2026-12-04 and the E2 note in engine/README.md.

Fixtures are built in memory: no temp files, so the tests run anywhere.
"""
from __future__ import annotations

import random
import unittest

from engine.backend.trace import routing_sanity


def rec(layer, tpos, ids, n_experts=None, step=None):
    o = {"v": 0, "layer": layer, "token_pos": tpos,
         "top_k": len(ids), "n_experts": n_experts or len(ids) * 8,
         "experts": [{"id": i, "w": 1.0 / len(ids)} for i in ids]}
    if step is not None:
        o["step"] = step
    return o


def routed(layers=2, groups=30, per_group=8, n=64, k=8, seed=7):
    """Independent per-token routing: draws from a concentrated pool."""
    rng = random.Random(seed)
    out = []
    for layer in range(layers):
        hot = rng.sample(range(n), max(k, n // 2))
        tpos = 0
        for _g in range(groups):
            for _t in range(per_group):
                out.append(rec(layer, tpos, rng.sample(hot, k), n_experts=n))
                tpos += 1
    return out


def dealt(layers=2, groups=30, per_group=8, n=64, k=8, seed=7):
    """The defect: each group of k rows uses every expert exactly once."""
    rng = random.Random(seed)
    assert groups * per_group == 0 or True
    out = []
    for layer in range(layers):
        tpos = 0
        for _g in range(groups):
            deck = list(range(n))
            rng.shuffle(deck)
            for t in range(per_group):
                out.append(rec(layer, tpos, deck[t * k:(t + 1) * k], n_experts=n))
                tpos += 1
    return out


class RealRouting(unittest.TestCase):
    def test_independent_routing_is_ok(self):
        s = routing_sanity(routed())
        self.assertEqual(s["verdict"], "ok", s["reasons"])
        self.assertEqual(s["grouping"], "position")
        self.assertGreater(s["multi_token_groups"], 20)
        self.assertLess(s["pooled_distinct_ratio"], 1.0)

    def test_single_token_steps_are_not_judged(self):
        # one row per group: distinct ids are guaranteed by the top-k set itself,
        # so the ratio test must skip these groups instead of calling them clean.
        trace = [rec(0, t, list(range(t % 50, t % 50 + 8)), n_experts=64, step=t)
                 for t in range(40)]
        s = routing_sanity(trace)
        self.assertEqual(s["grouping"], "step")
        self.assertEqual(s["multi_token_groups"], 0)
        self.assertEqual(s["verdict"], "ok", s["reasons"])

    def test_hot_expert_skew_does_not_trip_anything(self):
        trace = []
        for layer in range(2):
            for t in range(40):
                ids = [0, 1, 2, 3, 4, 5, 6, 7] if t % 2 else [0, 1, 2, 3, 8, 9, 10, 11]
                trace.append(rec(layer, t, ids, n_experts=64))
        s = routing_sanity(trace)
        self.assertEqual(s["verdict"], "ok", s["reasons"])


class DealtDeck(unittest.TestCase):
    def test_partition_is_defective(self):
        s = routing_sanity(dealt())
        self.assertEqual(s["verdict"], "defective", s["reasons"])
        self.assertEqual(s["partition_frac"], 1.0)
        self.assertTrue(any("partition" in r for r in s["reasons"]))
        self.assertTrue(any("zero-repeat" in r for r in s["reasons"]))

    def test_zero_repeat_catches_models_where_partition_cannot(self):
        # 512 experts x top_k 10: 100 slots can never cover every expert, so the
        # partition test is blind by construction; the repeat rate still is not.
        s = routing_sanity(dealt(groups=30, per_group=10, n=512, k=10))
        self.assertEqual(s["verdict"], "defective", s["reasons"])
        self.assertEqual(s["partition_frac"], 0.0)
        self.assertEqual(s["zero_repeat_frac"], 1.0)

    def test_step_grouping_is_used_when_present(self):
        # same ids, labelled by step: the grouping must follow `step`, not positions
        trace = []
        for step in range(4):
            for layer in range(2):
                deck = list(range(64))
                random.Random(step * 10 + layer).shuffle(deck)
                for t in range(8):
                    trace.append(rec(layer, step * 8 + t, deck[t * 8:(t + 1) * 8],
                                     n_experts=64, step=step))
        s = routing_sanity(trace)
        self.assertEqual(s["grouping"], "step")
        self.assertEqual(s["groups"], 8)
        self.assertEqual(s["verdict"], "defective", s["reasons"])


class EdgeCases(unittest.TestCase):
    def test_empty_trace_has_its_own_verdict(self):
        s = routing_sanity([])
        self.assertEqual(s["verdict"], "empty")
        self.assertEqual(s["lines"], 0)

    def test_partial_trailing_group_still_counts(self):
        trace = dealt(groups=30, per_group=8)[:30 * 8 * 2 - 3]
        s = routing_sanity(trace)
        self.assertEqual(s["verdict"], "defective", s["reasons"])


if __name__ == "__main__":
    unittest.main()
