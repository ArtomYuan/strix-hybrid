"""E0 tests: the GGUF/GSQ-RCO loader must produce exact byte arithmetic.

Ground truth below is hand-computed from the block-size/type-size table, on
purpose: if the reader and the test computed sizes with the same helper, a bug
in that helper would hide. So the expected numbers are written out literally.

    IQ4_XS (256,136)  row(4096)=16*136=2176   row(512)=2*136=272
    Q6_K   (256,210)  row(4096)=16*210=3360
    Q4_K   (256,144)  row(4096)=16*144=2304   row(512)=2*144=288
    Q2_K   (256,84)   row(4096)=16*84=1344
    F32    (1,4)      4096*4=16384
    BF16   (1,2)      4096*2=8192
"""
from __future__ import annotations

import os
import shutil
import struct
import tempfile
import unittest

from engine.core.placement.plan import Budget, plan, report
from engine.loader import gguf
from engine.loader.gsq_rco import classify, non_uniformity, slab_bytes_per_expert, units_of
from engine.loader.quanttypes import UnknownQuantTypeError
from engine.tests import _fixture

MiB = 1 << 20
TENSORS = [
    ("token_embd.weight", [4096, 1024], 23),            # IQ4_XS
    ("blk.0.attn_q.weight", [4096, 2048], 14),          # Q6_K
    ("blk.0.attn_kv_a_lin.weight", [4096, 1024], 12),   # Q4_K
    ("blk.0.attn_norm.weight", [4096], 0),              # F32
    ("blk.0.ffn_norm.weight", [4096], 0),               # F32
    ("blk.0.ffn_gate_shexp.weight", [4096, 512], 12),   # Q4_K shared expert
    ("blk.0.ffn_up_exps.weight", [4096, 512, 8], 10),   # Q2_K   bulk experts
    ("blk.0.ffn_down_exps.weight", [512, 4096, 8], 23), # IQ4_XS bulk experts
    ("output.weight", [4096, 256], 30),                 # BF16
]
EXPECTED_BYTES = [2228224, 6881280, 2359296, 16384, 16384, 1179648,
                  5505024, 8912896, 2097152]
EXPECTED_OFFSETS = [0, 2228224, 9109504, 11468800, 11485184, 11501568,
                    12681216, 18186240, 27099136]
TOTAL = sum(EXPECTED_BYTES)                       # 29196288
UP_SLAB, DOWN_SLAB = 688128, 1114112              # per-expert slab sizes

KV = {"general.architecture": "gsqtest", "general.name": "E0 synthetic",
      "general.alignment": 32, "general.quantization_version": 1,
      "test.scores": [0.5, 1.5, 2.5]}


class E0Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="e0-")
        self.path = os.path.join(self.dir, "mixed.gguf")
        self.truth = _fixture.write(self.path, TENSORS, KV)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestLoader(E0Base):
    def test_gate_passes(self):
        f = gguf.scan(self.path)
        self.assertEqual(gguf.gate(f), [])
        self.assertEqual(f.n_tensors, len(TENSORS))
        self.assertEqual(f.data_start, self.truth["data_start"])
        self.assertEqual(f.file_size, self.truth["file_size"])
        self.assertEqual(f.tensor_bytes, TOTAL)

    def test_sizes_offsets_are_literal(self):
        f = gguf.scan(self.path)
        got = {t.name: (t.nbytes, t.offset) for t in f.tensors}
        for (name, _d, _t), nb, off in zip(TENSORS, EXPECTED_BYTES, EXPECTED_OFFSETS):
            self.assertEqual(got[name], (nb, off), msg=name)

    def test_kv_types(self):
        f = gguf.scan(self.path)
        self.assertEqual(f.kv["general.architecture"], "gsqtest")
        self.assertEqual(f.kv["general.alignment"], 32)
        self.assertEqual(f.kv["test.scores"], [0.5, 1.5, 2.5])

    def test_truncation_is_detected(self):
        bad = os.path.join(self.dir, "trunc.gguf")
        shutil.copyfile(self.path, bad)
        with open(bad, "r+b") as fh:
            fh.truncate(os.path.getsize(self.path) - 1)
        f = gguf.scan(bad)
        self.assertTrue(gguf.gate(f), "a truncated file must fail the gate")

    def test_zero_tensor_file_is_not_called_truncated(self):
        # Same shape as llama.cpp's ggml-vocab-*.gguf fixtures: metadata only,
        # no data section, no alignment padding. Passing a gate that demanded a
        # padded data section would reject every vocab file.
        p = os.path.join(self.dir, "vocab.gguf")
        meta = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
                + struct.pack("<Q", 2) + _fixture._kv_str("general.architecture", "t")
                + _fixture._kv_u32("general.alignment", 32))
        with open(p, "wb") as fh:
            fh.write(meta)
        f = gguf.scan(p)
        self.assertEqual(gguf.gate(f), [])
        self.assertEqual(f.data_start, f.header_end)
        self.assertEqual(f.tensor_bytes, 0)
        self.assertEqual(f.n_tensors, 0)

    def test_non_standard_type_is_refused(self):
        # id 31 = Q4_0_4_4, removed from GGUF: the loader must refuse, not size
        # it wrong (ADR 0011: the engine reads standard GGUF tensor types only).
        p = os.path.join(self.dir, "bad.gguf")
        self.assertRaises(UnknownQuantTypeError,
                          _fixture.write, p, [("x.weight", [4096, 4], 31)], KV)


class TestExpertUnits(E0Base):
    def test_slabs_are_exact_and_contiguous(self):
        f = gguf.scan(self.path)
        up = [t for t in f.tensors if t.name == "blk.0.ffn_up_exps.weight"][0]
        down = [t for t in f.tensors if t.name == "blk.0.ffn_down_exps.weight"][0]
        self.assertEqual(slab_bytes_per_expert(up), UP_SLAB)
        self.assertEqual(slab_bytes_per_expert(down), DOWN_SLAB)
        self.assertEqual(slab_bytes_per_expert(
            [t for t in f.tensors if t.name == "blk.0.attn_q.weight"][0]), None)
        u = units_of(f)
        ex = [x for x in u if x.kind == "expert"]
        self.assertEqual(len(ex), 16)
        self.assertEqual(sum(x.bytes for x in ex), up.nbytes + down.nbytes)
        ups = sorted([x for x in ex if x.tensor == up.name], key=lambda x: x.expert_index)
        self.assertEqual([x.offset for x in ups],
                         [up.offset + i * UP_SLAB for i in range(8)])
        self.assertTrue(all(x.aligned for x in ex))
        self.assertTrue(all(x.n_experts == 8 and x.expert_index is not None for x in ex))

    def test_non_uniformity_signal(self):
        f = gguf.scan(self.path)
        nu = non_uniformity(units_of(f))
        self.assertEqual(nu["experts"], 16)
        self.assertEqual(nu["distinct_types"], 2)
        self.assertEqual(nu["min_bytes"], UP_SLAB)
        self.assertEqual(nu["max_bytes"], DOWN_SLAB)
        self.assertEqual(nu["expert_bytes_total"], 8 * (UP_SLAB + DOWN_SLAB))
        self.assertAlmostEqual(nu["spread_ratio"], DOWN_SLAB / UP_SLAB, places=6)

    def test_classify(self):
        for name, kind in [("blk.3.attn_qkv.weight", "attention"),
                           ("blk.3.kv_b.weight", "kv"),
                           ("blk.3.attn_norm.weight", "norm"),
                           ("blk.3.ffn_up_exps.weight", "expert"),
                           ("blk.3.experts.7.up.weight", "expert"),
                           ("blk.3.ffn_down_shexp.weight", "shared"),
                           ("token_embd.weight", "embedding"),
                           ("output.weight", "embedding"),
                           ("blk.3.wv.bias", "norm"),
                           ("some.other.thing", "other")]:
            self.assertEqual(classify(name)[0], kind, msg=name)


class TestPlacement(E0Base):
    def setUp(self):
        super().setUp()
        self.f = gguf.scan(self.path)
        self.units = units_of(self.f)

    def test_accounting_is_exact(self):
        b = Budget(vram=10 * MiB, ram=20 * MiB)
        p = plan(self.units, b)
        rep = report(p, self.f.tensor_bytes)
        self.assertTrue(rep["accounting_exact"])
        self.assertEqual(rep["sum_assigned"], TOTAL)
        self.assertEqual(sum(rep["tiers"].values()), TOTAL)

    def test_mandatory_go_to_vram(self):
        p = plan(self.units, Budget(vram=10 * MiB, ram=64 * MiB))
        for r in p.rows:
            if r.unit.kind in ("attention", "kv", "norm"):
                self.assertEqual(r.tier, "VRAM", msg=r.unit.uid)

    def test_smaller_experts_are_cached_first(self):
        # ADR 0010 + 0012 mechanism: same budget, smaller units -> more cached.
        p = plan(self.units, Budget(vram=10 * MiB, ram=64 * MiB))
        ex = [r for r in p.rows if r.unit.kind == "expert"]
        ups = [r for r in ex if r.unit.bytes == UP_SLAB]
        self.assertEqual(len(ups), 8)
        self.assertGreater(ups[0].score, max(r.score for r in ex if r.unit.bytes == DOWN_SLAB))
        self.assertEqual(min(r.unit.uid for r in ex if r.tier == "VRAM").startswith(
            "blk.0.ffn_up_exps"), True)

    def test_tiering_fills_then_spills(self):
        p = plan(self.units, Budget(vram=10 * MiB, ram=4 * MiB))
        t = p.totals()
        self.assertEqual(sum(t.values()), TOTAL)
        self.assertLessEqual(t["VRAM"], 10 * MiB)
        self.assertLessEqual(t["RAM"], 4 * MiB)
        self.assertGreater(t["SSD"], 0)
        biggest = max((r for r in p.rows if r.unit.kind == "embedding"),
                      key=lambda r: r.unit.bytes)
        self.assertEqual(biggest.tier, "SSD")

    def test_hotness_prior_changes_placement(self):
        from engine.loader.gsq_rco import Unit
        base = plan(self.units, Budget(vram=10 * MiB, ram=4 * MiB)).totals()
        for u in self.units:
            if u.kind == "expert" and u.tensor.endswith("ffn_down_exps.weight"):
                u.hotness = 1e6
        hot = plan(self.units, Budget(vram=10 * MiB, ram=4 * MiB)).totals()
        self.assertNotEqual(base["VRAM"], hot["VRAM"])
        self.assertEqual(sum(hot.values()), TOTAL)

    def test_residency_prior_reported_as_prior(self):
        p = plan(self.units, Budget(vram=10 * MiB, ram=64 * MiB))
        e = p.expert_residency()
        self.assertEqual(e["experts"], 16)
        self.assertLessEqual(e["resident_experts_prior"], 16)
        self.assertTrue(0.0 <= e["hit_rate_prior_by_bytes"] <= 1.0)
        self.assertNotIn("measured_hit_rate", e)


@unittest.skipUnless(os.environ.get("ENGINE_GGUF_SAMPLE"),
                     "set ENGINE_GGUF_SAMPLE=/path/to/real.gguf to run")
class TestRealSample(unittest.TestCase):
    def test_real_file_gate(self):
        path = os.environ["ENGINE_GGUF_SAMPLE"]
        f = gguf.scan(path)
        self.assertEqual(gguf.gate(f), [])
        u = units_of(f)
        self.assertEqual(sum(x.bytes for x in u), f.tensor_bytes)
        self.assertGreater(len(u), 0)


if __name__ == "__main__":
    unittest.main()
