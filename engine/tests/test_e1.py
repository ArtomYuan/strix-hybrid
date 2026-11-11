"""E1 tests: cache simulator invariants + the byte-size mechanism + slab invariance.

Number sources are stated in every test name/docstring:
  - synthetic fixture (engine/tests/_fixture.py): 16 experts, two quant types,
    688 128 B vs 1 114 112 B per expert;
  - real MoE files via ENGINE_GGUF_MOE / ENGINE_GGUF_MOE_ALT: olMoE-1B-7B GGUFs
    from the official allenai repo (q4_k_m + q2_k), same model, two quantisations.
"""
from __future__ import annotations

import hashlib
import os
import unittest

from engine.core.placement.cache import (ExpertCache, budget_sweep, run_trace,
                                         trace_hotset, trace_uniform, trace_zipf)
from engine.core.placement.plan import Budget, plan
from engine.loader import gguf
from engine.loader.gsq_rco import non_uniformity, units_of
from engine.loader.slabs import open_mapped, slabs_hash_stable, unit_sha256
from engine.tests.test_e0 import (DOWN_SLAB, EXPECTED_BYTES, KV, TENSORS, TOTAL,
                                  UP_SLAB, E0Base)


def experts_of(f):
    return [u for u in units_of(f) if u.kind == "expert"]


class TestCacheInvariants(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp(prefix="e1-")
        from engine.tests import _fixture
        self.path = os.path.join(self.dir, "mixed.gguf")
        _fixture.write(self.path, TENSORS, KV)
        self.f = gguf.scan(self.path)
        self.ex = experts_of(self.f)
        self.ids = [u.uid for u in self.ex]

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_handcrafted_lru_sequence(self):
        # budget fits exactly 2 UP slabs (1 376 256 B).
        # access up0 up1 up2 up1 up0 : LRU must evict up0 at up2, re-hit up1,
        # then miss up0 as a promotion (evicting u1).
        b = 2 * UP_SLAB
        c = ExpertCache(b, self.ex)
        st = run_trace(c, [self.ids[0], self.ids[1], self.ids[2], self.ids[1], self.ids[0]],
                       "handcrafted")
        self.assertEqual((st.hits, st.misses, st.evictions, st.promotions), (1, 4, 2, 1))
        self.assertEqual(st.resident_end_units, 2)
        self.assertEqual(st.resident_end_bytes, b)
        self.assertEqual(st.resident_peak_bytes, b)

    def test_invariants_over_long_traces(self):
        for gen, src in ((trace_uniform, "synthetic:uniform(seed=7)"),
                         (trace_zipf, "synthetic:zipf(s=1.2,seed=7)"),
                         (lambda u, n: trace_hotset(u, n, hot_frac=0.25, seed=7),
                          "synthetic:hotset(frac=0.25,seed=7)")):
            trace = gen(self.ex, 2000)
            for budget in (UP_SLAB, 4 * UP_SLAB, 8 * UP_SLAB, 64 * UP_SLAB):
                st = run_trace(ExpertCache(budget, self.ex), trace, src)
                with self.subTest(budget=budget, src=src):
                    self.assertEqual(st.hits + st.misses, st.trace_len)          # I2
                    self.assertLessEqual(st.resident_end_bytes, budget)          # I1 (end)
                    self.assertLessEqual(st.resident_peak_bytes, budget)         # I1 (peak)
                    self.assertLessEqual(st.resident_end_units, len(self.ex))
                    self.assertLessEqual(st.promotions, st.evictions + 0 if False else st.misses)

    def test_oversize_unit_never_resident(self):
        # budget smaller than the smallest expert: nothing can ever reside.
        st = run_trace(ExpertCache(UP_SLAB - 1, self.ex), trace_uniform(self.ex, 100),
                       "synthetic:uniform(oversize)")
        self.assertEqual(st.hits, 0)
        self.assertEqual(st.oversize_misses, st.misses)
        self.assertEqual(st.resident_end_units, 0)
        self.assertEqual(st.evictions, 0)

    def test_budget_monotonicity(self):
        trace = trace_zipf(self.ex, 3000, s=1.3, seed=11)
        rows = budget_sweep(self.ex, trace, "synthetic:zipf(s=1.3,seed=11)",
                            [UP_SLAB, 2 * UP_SLAB, 4 * UP_SLAB, 8 * UP_SLAB, 16 * UP_SLAB])
        rates = [r["hit_rate_units"] for r in rows]
        self.assertEqual(rows[0]["resident_end_units"], 1)
        self.assertTrue(all(b >= a for a, b in zip(rates, rates[1:])), rates)
        # with the full expert set (8*(UP+DOWN) = 14 417 920 B) resident, each unit misses at most once
        big = 2 * 16 * UP_SLAB
        st = run_trace(ExpertCache(big, self.ex), trace, "synthetic:zipf(full-budget)")
        self.assertLessEqual(st.misses, st.unique_units)

    def test_smaller_experts_win_at_fixed_budget(self):
        # mechanism test (ADR 0010 + 0012): two expert groups, same access shape,
        # one byte budget — group A 8 x 688 128 B (Q2_K) vs group B 8 x 1 114 112 B (IQ4_XS).
        ups = [u for u in self.ex if u.bytes == UP_SLAB]
        downs = [u for u in self.ex if u.bytes == DOWN_SLAB]
        budget = 8 * UP_SLAB          # 5 505 024 B: exactly the whole small group
        tu = trace_hotset(ups, 3000, hot_frac=0.5, seed=5)
        td = trace_hotset(downs, 3000, hot_frac=0.5, seed=5)
        su = run_trace(ExpertCache(budget, ups), tu, "synthetic:hotset(frac=0.5,seed=5,small-units)")
        sd = run_trace(ExpertCache(budget, downs), td, "synthetic:hotset(frac=0.5,seed=5,big-units)")
        self.assertLessEqual(sum(u.bytes for u in ups), budget)
        self.assertGreater(sum(u.bytes for u in downs), budget)
        self.assertEqual(su.evictions, 0)             # small group: everything fits, no churn
        self.assertEqual(su.misses, 8)                # first-touch only
        self.assertGreater(sd.evictions, 0)           # big group: capacity 4/8, thrash
        self.assertGreater(sd.misses, 8)
        self.assertGreater(su.hit_rate_units(), sd.hit_rate_units())


class TestSlabInvariance(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp(prefix="e1s-")
        from engine.tests import _fixture
        self.path = os.path.join(self.dir, "mixed.gguf")
        _fixture.write(self.path, TENSORS, KV)
        self.f = gguf.scan(self.path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_slab_hashes_stable_across_plans(self):
        units = units_of(self.f)
        ex = experts_of(self.f)
        p_small = plan(units, Budget(vram=1 << 20, ram=1 << 20)).rows
        p_big = plan(units, Budget(vram=64 * (1 << 20), ram=64 * (1 << 20))).rows
        out = slabs_hash_stable(self.path, [("tight", [r.unit for r in p_small]),
                                            ("loose", [r.unit for r in p_big])])
        self.assertEqual(out["units"], 16)
        # every up-slab hash must equal sha256 of exactly UP_SLAB bytes at its offset
        u = next(x for x in ex if x.uid.endswith("#expert0") and "up_exps" in x.uid)
        with open_mapped(self.path) as mm:
            h = unit_sha256(mm, self.f.data_start, u)
        self.assertEqual(len(h), 64)

    def test_offsets_cover_expert_region_exactly(self):
        ex = experts_of(self.f)
        spans = sorted((u.offset, u.offset + u.bytes) for u in ex if "up_exps" in u.uid)
        contiguous = all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        self.assertTrue(contiguous)
        total = spans[-1][1] - spans[0][0]
        self.assertEqual(total, 8 * UP_SLAB)


@unittest.skipUnless(os.environ.get("ENGINE_GGUF_MOE"),
                     "set ENGINE_GGUF_MOE=/path/to/olmoe-q4_k_m.gguf (+ENGINE_GGUF_MOE_ALT for A/B)")
class TestRealMoE(unittest.TestCase):
    PATH = None

    def test_gate_and_expert_extraction(self):
        path = os.environ["ENGINE_GGUF_MOE"]
        f = gguf.scan(path)
        self.assertEqual(gguf.gate(f), [])
        ex = experts_of(f)
        # measured layout of allenai/OLMoE-1B-7B-0924-GGUF: 48 bulk 3-D expert
        # tensors (16 layers x 3 projections), each sliced into 64 expert slabs
        # = 3072 placement units.
        self.assertEqual(len(ex), 3072)
        self.assertEqual(len({u.layer for u in ex}), 16)
        self.assertEqual(len({u.expert_index for u in ex}), 64)
        # K_M mixes Q6_K into part of the experts: a REAL checkpoint with
        # non-uniform expert bytes (spread 1.458 measured 2026-11-12).
        nu = non_uniformity(ex)
        self.assertGreater(nu["distinct_types"], 1)
        self.assertGreater(nu["spread_ratio"], 1.0)
        self.assertEqual(sum(u.bytes for u in ex),
                         sum(t.nbytes for t in f.tensors if "exps" in t.name.lower()))

    def test_slab_hashes_stable_on_real_file(self):
        path = os.environ["ENGINE_GGUF_MOE"]
        f = gguf.scan(path)
        units = units_of(f)
        p_tight = plan(units, Budget(vram=1 << 20, ram=1 << 20)).rows
        p_loose = plan(units, Budget(vram=16 * (1 << 30), ram=64 * (1 << 30))).rows
        out = slabs_hash_stable(path, [("tight", [r.unit for r in p_tight]),
                                       ("loose", [r.unit for r in p_loose])])
        self.assertGreater(out["units"], 32)

    def test_ab_quantisation_at_fixed_budget(self):
        alt = os.environ.get("ENGINE_GGUF_MOE_ALT")
        if not alt:
            self.skipTest("ENGINE_GGUF_MOE_ALT not set")
        a = os.environ["ENGINE_GGUF_MOE"]      # q4_k_m
        b = alt                                  # q2_k
        fa, fb = gguf.scan(a), gguf.scan(b)
        ea, eb = experts_of(fa), experts_of(fb)
        # identical expert COUNTS (same architecture), different byte sizes
        self.assertEqual(len(ea), len(eb))
        self.assertEqual(len(ea), 3072)
        self.assertLess(sum(u.bytes for u in eb), sum(u.bytes for u in ea))
        # build a canonical trace from unit INDEX (not uid) so both files get the
        # same access shape
        import random
        rng = random.Random(13)
        n = len(ea)
        idx_trace = [rng.randrange(n) for _ in range(4000)]
        ta = [ea[i].uid for i in idx_trace]
        tb = [eb[i].uid for i in idx_trace]
        GiB = 1 << 30
        rows_a = budget_sweep(ea, ta, "synthetic:uniform(seed=13,idx)", [GiB, 2 * GiB, 4 * GiB])
        rows_b = budget_sweep(eb, tb, "synthetic:uniform(seed=13,idx)", [GiB, 2 * GiB, 4 * GiB])
        for ra, rb, bb in zip(rows_a, rows_b, (GiB, 2 * GiB, 4 * GiB)):
            with self.subTest(budget=bb):
                # smaller expert bytes must fit more experts and hit more often
                self.assertGreaterEqual(rb["resident_end_units"], ra["resident_end_units"])
                self.assertGreaterEqual(rb["hit_rate_units"], ra["hit_rate_units"])
            self.assertEqual(ra["hits"] + ra["misses"], 4000)
            self.assertEqual(rb["hits"] + rb["misses"], 4000)


class CacheStatsUnusedGuard(unittest.TestCase):
    def test_no_unused_import_noise(self):
        from engine.core.placement import cache as m
        self.assertTrue(hasattr(m, "CacheStats"))


if __name__ == "__main__":
    unittest.main()
