"""E2/KV tests: per-layer KV accounting, and the size of the scalar shortcut's error.

Every constant here has a source, and the source is a measurement, not a guess:

  - Qwen3.8-Flash-Next metadata (GGUF, shard 1 of 4): block_count 48,
    attention.head_count_kv 2, key/value_length 256, full_attention_interval 4,
    attention.indexer head_count 4 / key_length 128;
  - loader accounting on the lab box: 12 full-attention layers keep K+V f16
    (2048 B per layer per token), the indexer cache is K-only and measured at
    512 B per layer per token, recurrent state 112.57 MiB per context;
  - driver measurement: 30,976 B/token (GTT peak difference, -c 16384 vs 32768).

The point of the suite is that 30,720 (layer-aware) and 98,304 (scalar) are both
computable from the same metadata, and only the first one is the model's KV.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest

from engine.cli import kv_budget
from engine.core.placement import kv

MIB = 1 << 20

QWEN_META = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 48,
    "qwen4exp.attention.head_count": 24,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.attention.key_length": 256,
    "qwen4exp.attention.value_length": 256,
    "qwen4exp.embedding_length": 2560,
    "qwen4exp.context_length": 262144,
    "qwen4exp.full_attention_interval": 4,
    "qwen4exp.ssm.state_size": 128,
    "qwen4exp.attention.indexer.head_count": 4,
    "qwen4exp.attention.indexer.key_length": 128,
    "qwen4exp.attention.indexer.top_k": 2048,
}

MEASURED_PER_TOKEN = 30976          # GTT peak delta / 16384, lab box 2026-12-03
LOADER_PER_TOKEN = 30720            # 12 x 2048 (K+V) + 12 x 512 (indexer)
RECURRENT_STATE_BYTES = 118038200   # 112.57 MiB, loader line for the same run


def qwen_spec(indexer=512):
    return kv.spec_from_metadata(QWEN_META, indexer_bytes_per_layer_token=indexer,
                                 fixed_bytes=RECURRENT_STATE_BYTES)


class TestPerTokenAccounting(unittest.TestCase):
    def test_layer_aware_matches_loader_accounting(self):
        spec = qwen_spec()
        self.assertEqual(spec.n_full_attention_layers, 12)
        self.assertEqual(spec.per_full_layer_token(), 2048 + 512)
        self.assertEqual(kv.kv_bytes_per_token(spec), LOADER_PER_TOKEN)

    def test_scalar_formula_reproduces_the_96_kib_error(self):
        # Every layer treated as full attention, indexer left out: the number the
        # handoff carried (48 x 2 x 2 x 256 x 2 = 98,304 B).
        self.assertEqual(kv.scalar_bytes_per_token(qwen_spec()), 98304)
        # and the honest spec is 3.2x smaller
        self.assertAlmostEqual(98304 / kv.kv_bytes_per_token(qwen_spec()), 3.2, places=1)

    def test_measured_slope_is_within_the_gate_tolerance(self):
        predicted = kv.kv_bytes_per_token(qwen_spec())
        rel = abs(MEASURED_PER_TOKEN - predicted) / predicted
        self.assertLess(rel, 0.03)

    def test_indexer_counts_only_on_full_attention_layers(self):
        with_indexer = kv.kv_bytes_per_token(qwen_spec(indexer=512))
        without = kv.kv_bytes_per_token(qwen_spec(indexer=0))
        self.assertEqual(with_indexer - without, 12 * 512)

    def test_no_interval_means_scalar_and_says_so(self):
        meta = dict(QWEN_META)
        del meta["qwen4exp.full_attention_interval"]
        spec = kv.spec_from_metadata(meta, indexer_bytes_per_layer_token=512)
        self.assertEqual(spec.n_full_attention_layers, 48)
        # every layer full attention, indexer included: 48 x (2048 + 512)
        self.assertEqual(kv.kv_bytes_per_token(spec), 122880)
        # the scalar shortcut drops the indexer: 48 x 2048
        self.assertEqual(kv.scalar_bytes_per_token(spec), 98304)
        self.assertTrue(any("overestimates hybrids" in n for n in spec.notes))

    def test_derived_indexer_is_flagged_when_it_disagrees(self):
        spec = kv.spec_from_metadata(QWEN_META)  # no measured value given
        self.assertEqual(spec.indexer_bytes_per_layer_token, 4 * 128 * 2)
        self.assertTrue(any("512 B" in n for n in spec.notes))


class TestBlockQuantisedCache(unittest.TestCase):
    """`-ctk/-ctv` change the arithmetic from per element to per 32-element block.

    Constants below are the loader's own lines on the lab checkpoint at 8192
    cells: `K (f16): 96.00 MiB, V (f16): 96.00 MiB` plus an indexer cache of
    `48.00 MiB`, and with `-ctk q8_0 -ctv q8_0` the same two caches report
    `51.00 MiB` each and `25.50 MiB` — i.e. the indexer follows the K type.
    """

    def qwen(self, kt, vt, elements=256):
        return kv.spec_from_metadata(QWEN_META, k_type=kt, v_type=vt,
                                     indexer_elements_per_layer_token=elements)

    def test_row_bytes_are_ggml_block_layouts(self):
        self.assertEqual(kv.row_bytes(512, "f16"), 1024)
        self.assertEqual(kv.row_bytes(512, "q8_0"), 544)   # 16 blocks x 34 B
        self.assertEqual(kv.row_bytes(512, "q4_0"), 288)   # 16 blocks x 18 B
        self.assertEqual(kv.row_bytes(256, "q8_0"), 272)   # indexer, 8 blocks
        self.assertEqual(kv.row_bytes(256, "q4_0"), 144)

    def test_f16_spec_is_unchanged_by_the_new_fields(self):
        spec = self.qwen("f16", "f16")
        self.assertEqual(kv.kv_bytes_per_token(spec), LOADER_PER_TOKEN)
        self.assertEqual(kv.kv_total(spec, 8192), 251658240)  # 240.00 MiB

    def test_q8_0_matches_the_loader_allocation(self):
        spec = self.qwen("q8_0", "q8_0")
        self.assertEqual(spec.per_full_layer_token(), 544 + 544 + 272)
        self.assertEqual(kv.kv_bytes_per_token(spec), 16320)
        # 102.00 MiB (K+V) + 25.50 MiB (indexer) = 127.50 MiB
        self.assertEqual(kv.kv_total(spec, 8192), 133693440)

    def test_q4_0_matches_half_of_q8_0_rounded_to_blocks(self):
        spec = self.qwen("q4_0", "q4_0")
        self.assertEqual(kv.kv_bytes_per_token(spec), 8640)
        self.assertEqual(kv.kv_total(spec, 8192), 70778880)   # 67.50 MiB

    def test_indexer_follows_the_k_type(self):
        for kt, expect in (("f16", 512), ("q8_0", 272), ("q4_0", 144)):
            self.assertEqual(self.qwen(kt, kt).indexer_bytes_per_layer_token, expect)

    def test_mixed_cache_sizes_each_side_separately(self):
        spec = self.qwen("q8_0", "f16")
        self.assertEqual(spec.per_full_layer_token(), 544 + 1024 + 272)
        self.assertEqual(kv.kv_bytes_per_token(spec), 22080)

    def test_262k_savings_and_which_arm_can_clear_four_gib(self):
        base = kv.kv_total(self.qwen("f16", "f16"), 262144)
        q8 = kv.kv_total(self.qwen("q8_0", "q8_0"), 262144)
        q4 = kv.kv_total(self.qwen("q4_0", "q4_0"), 262144)
        self.assertEqual(base, 8053063680)
        self.assertEqual(q8, 4278190080)
        self.assertEqual(q4, 2264924160)
        self.assertEqual(base - q8, 3774873600)
        self.assertEqual(base - q4, 5788139520)
        # pre-registered: q8_0 cannot clear a 4 GiB drop, q4_0 can
        self.assertLess(base - q8, 4 * kv.GiB)
        self.assertGreater(base - q4, 4 * kv.GiB)

    def test_a_row_that_is_not_whole_blocks_is_refused(self):
        meta = dict(QWEN_META)
        meta["qwen4exp.attention.key_length"] = 20   # 2 x 20 = 40, not a multiple of 32
        with self.assertRaises(ValueError) as ctx:
            kv.spec_from_metadata(meta, k_type="q8_0", v_type="q8_0",
                                  indexer_elements_per_layer_token=256)
        self.assertIn("32-element blocks", str(ctx.exception))

    def test_unknown_cache_type_is_refused(self):
        with self.assertRaises(ValueError):
            kv.spec_from_metadata(QWEN_META, k_type="q6_k", v_type="f16")


class TestContextTotals(unittest.TestCase):
    def test_fixed_part_does_not_scale_with_context(self):
        spec = qwen_spec()
        self.assertEqual(kv.kv_total(spec, 0), RECURRENT_STATE_BYTES)
        self.assertEqual(kv.kv_total(spec, 262144) - kv.kv_total(spec, 0),
                         262144 * LOADER_PER_TOKEN)

    def test_262k_kv_is_7_5_gib_not_24(self):
        spec = qwen_spec()
        total = kv.kv_total(spec, 262144)
        self.assertEqual(total, 8053063680 + RECURRENT_STATE_BYTES)
        self.assertAlmostEqual(total / kv.GiB, 7.61, places=2)
        scalar = kv.scalar_bytes_per_token(spec) * 262144
        self.assertAlmostEqual(scalar / kv.GiB, 24.0, places=1)

    def test_negative_context_is_refused(self):
        with self.assertRaises(ValueError):
            kv.kv_total(qwen_spec(), -1)


class TestPlacement(unittest.TestCase):
    def test_fits_device_uses_no_host_memory(self):
        plan = kv.plan_kv(qwen_spec(), 262144, vram_free=8 * kv.GiB)
        self.assertTrue(plan.fits)
        self.assertEqual(plan.ram_bytes, 0)
        self.assertEqual(plan.vram_bytes, plan.total)
        self.assertTrue(plan.accounting_exact())

    def test_spill_keeps_the_books_exact_and_names_the_cost(self):
        plan = kv.plan_kv(qwen_spec(), 262144, vram_free=4 * kv.GiB)
        self.assertEqual(plan.vram_bytes + plan.ram_bytes, plan.total)
        self.assertTrue(plan.accounting_exact())
        self.assertTrue(any("-nkvo" in w for w in plan.warnings))

    def test_short_host_memory_is_not_fit(self):
        plan = kv.plan_kv(qwen_spec(), 262144, vram_free=4 * kv.GiB,
                          ram_free=1 * kv.GiB)
        self.assertFalse(plan.fits)
        self.assertTrue(any("does not fit" in w for w in plan.warnings))

    def test_metadata_without_architecture_is_refused(self):
        with self.assertRaises(ValueError):
            kv.spec_from_metadata({"qwen4exp.block_count": 48})


class TestCli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="kv-")
        self.meta = os.path.join(self.dir, "meta.json")
        with open(self.meta, "w", encoding="utf-8") as fh:
            json.dump(QWEN_META, fh)
        self.md = os.path.join(self.dir, "kv.md")
        self.js = os.path.join(self.dir, "kv.json")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _run_cli(self, argv):
        # the CLI prints its table; keep the test output readable
        with contextlib.redirect_stdout(io.StringIO()):
            return kv_budget.main(argv)

    def test_cli_reads_gguf_metadata(self):
        # The --gguf branch is the one that ships to the lab box; exercise it on a
        # synthetic file written with the same metadata keys as the real checkpoint.
        from engine.tests import _fixture
        path = os.path.join(self.dir, "kvmeta.gguf")
        _fixture.write(path, [("blk.0.attn_q.weight", [32, 32], 0)], QWEN_META)
        md = os.path.join(self.dir, "gguf.md")
        rc = self._run_cli(["--gguf", path, "--ctx", "8192,262144", "--vram", "8",
                            "--indexer-bytes", "512", "--fixed-mib", "112.57",
                            "--md", md])
        self.assertEqual(rc, 0)
        with open(md, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("30.00 KiB", text)
        self.assertIn("| 262144 | 8171101880 | 7.610 |", text)

    def test_cli_writes_markdown_and_json(self):
        rc = self._run_cli(["--meta", self.meta, "--ctx", "8192,262144",
                            "--vram", "8", "--indexer-bytes", "512",
                            "--fixed-mib", "112.57",
                            "--md", self.md, "--json", self.js])
        self.assertEqual(rc, 0)
        with open(self.js, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertEqual(payload["per_token_bytes"], LOADER_PER_TOKEN)
        self.assertEqual(payload["scalar_per_token_bytes"], 98304)
        self.assertEqual([r["ctx"] for r in payload["rows"]], [8192, 262144])
        self.assertEqual(payload["rows"][0]["fixed_bytes"] if "fixed_bytes" in payload["rows"][0]
                         else payload["spec"]["fixed_bytes"], int(112.57 * MIB))
        with open(self.md, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("30.00 KiB", text)
        self.assertIn("96.00 KiB", text)

    def test_cli_quantized_cache(self):
        js = os.path.join(self.dir, "kv-q8.json")
        md = os.path.join(self.dir, "kv-q8.md")
        rc = self._run_cli(["--meta", self.meta, "--ctx", "8192,262144",
                            "--ctk", "q8_0", "--ctv", "q8_0",
                            "--indexer-elements", "256", "--md", md, "--json", js])
        self.assertEqual(rc, 0)
        with open(js, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertEqual(payload["spec"]["k_type"], "q8_0")
        self.assertEqual(payload["spec"]["v_type"], "q8_0")
        self.assertEqual(payload["per_token_bytes"], 16320)
        self.assertEqual(payload["rows"][0]["total_bytes"], 133693440)
        self.assertEqual(payload["rows"][1]["total_bytes"], 4278190080)
        with open(md, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("K (q8_0), V (q8_0)", text)
        self.assertIn("15.94 KiB", text)


if __name__ == "__main__":
    unittest.main()
