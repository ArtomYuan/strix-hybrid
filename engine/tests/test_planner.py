"""S2 planner: the measured table, the refusals it implies, and the CLI on top of it."""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from engine.cli import plan_run
from engine.serve import planner


class PlannerTest(unittest.TestCase):
    def test_default_is_the_safe_profile(self):
        cfg = planner.recommend(8192)
        self.assertEqual(cfg.flags(), ["-b", "2048", "-ub", "512", "-fa", "off", "-lm", "mmap"])
        self.assertFalse(cfg.changes_output())

    def test_fa_only_when_explicitly_allowed(self):
        self.assertEqual(planner.recommend(131072).fa, "off")
        self.assertEqual(planner.recommend(131072, allow_output_change=True).fa, "on")

    def test_ubatch_2048_is_refused_at_128k_but_fine_at_8k(self):
        big = planner.RunConfig(ubatch=2048)
        self.assertEqual(planner.problems(big, 8192), [])
        why = planner.problems(big, 131072)
        self.assertEqual(len(why), 1)
        self.assertIn("OOM", why[0])

    def test_load_mode_none_is_refused_at_128k(self):
        cfg = planner.RunConfig(load_mode="none")
        self.assertEqual(planner.problems(cfg, 8192), [])
        self.assertTrue(planner.problems(cfg, 131072))

    def test_beyond_the_model_context_is_a_problem(self):
        why = planner.problems(planner.SAFE, 300000)
        self.assertEqual(len(why), 1)
        self.assertIn("exceeds", why[0])

    def test_expected_pp_uses_the_nearest_swept_context(self):
        self.assertEqual(planner.expected_pp(planner.SAFE, 7000), 585.2)
        self.assertEqual(planner.expected_pp(planner.SAFE, 100000), 220.3)
        self.assertIsNone(planner.expected_pp(planner.RunConfig(batch=4096), 8192))

    def test_table_matches_the_recorded_sweep(self):
        self.assertEqual(planner.TABLE[(2048, 512, "on", "mmap")][117_914], 316.4)
        self.assertNotIn(117_914, planner.TABLE[(2048, 512, "off", "none")])  # aborted

    def test_cli_prints_flags_and_exits_zero(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan_run.main(["--ctx", "131072"])
        self.assertEqual(rc, 0)
        self.assertTrue(buf.getvalue().startswith(
            "-np 1 --kv-unified-per-slot 131072 -b 2048 -ub 512 -fa off -lm mmap"))

    def test_cli_honours_explicit_slots(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan_run.main(["--ctx", "131072", "--slots", "4"])
        self.assertEqual(rc, 0)
        self.assertTrue(buf.getvalue().startswith(
            "-np 4 --kv-unified-per-slot 131072 -b 2048 -ub 512 -fa off -lm mmap"))

    def test_cli_json_reports_refusals(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan_run.main(["--ctx", "131072", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["expected_pp_tps"], 220.3)
        self.assertEqual(len(payload["refusals"]), 2)

    def test_cli_exits_nonzero_past_the_model_limit(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(plan_run.main(["--ctx", "300000"]), 2)

    # -- S3: slot plans ----------------------------------------------------
    def test_slot_plan_sizes_the_pool_to_the_request(self):
        # no `slots=` means one request, one slot (ADR-0025 §3); concurrency is opt-in
        self.assertEqual(planner.slot_plan(131_072).slots, 1)
        self.assertEqual(planner.slot_plan(262_144).slots, 1)
        self.assertEqual(planner.slot_plan(8_192).slots, 1)
        # the pool follows the request: 64K asks for 1x64K, not 4x128K
        self.assertEqual(planner.slot_plan(65_536).ctx_per_slot, 65_536)

    def test_slot_plan_maximises_concurrency_when_asked(self):
        self.assertEqual(planner.slot_plan(131_072, slots=4).slots, 4)
        self.assertEqual(planner.slot_plan(8_192, slots=4).slots, 4)
        self.assertEqual(planner.slot_plan(262_144, slots=4).slots, 2)   # 4x256K needs FA
        self.assertEqual(planner.slot_plan(65_536, slots=4).ctx_per_slot, 65_536)

    def test_235k_request_gets_one_slot_not_two(self):
        # B-planner: the pool is the request, 262,144 for 235,885 tokens, not 2.2x that
        plan = planner.slot_plan(235_885)
        self.assertEqual((plan.slots, plan.ctx_per_slot), (1, 262_144))
        self.assertFalse(plan.changes_output())
        self.assertEqual(planner.slot_plan(235_885, slots=2).slots, 2)

    def test_an_impossible_slot_count_falls_back_instead_of_raising(self):
        # 99 slots is not in the table: take the most it can give, do not invent a tier
        self.assertEqual(planner.slot_plan(131_072, slots=99).slots, 4)
        self.assertEqual(planner.slot_plan(300_000, slots=4).slots, 1)   # only 512K fits

    def test_512k_needs_flash_attention_and_says_so(self):
        plan = planner.slot_plan(300_000)
        self.assertEqual(plan.slots, 1)
        self.assertTrue(plan.rope)
        self.assertEqual(plan.fa, "on")
        self.assertIn("-fa", plan.flags())
        self.assertTrue(plan.changes_output())

    def test_slot_refusal_is_empty_below_256k(self):
        self.assertIsNone(planner.slot_refusal(131_072))

    def test_slot_plan_flags_use_kv_unified_per_slot(self):
        self.assertEqual(planner.slot_plan(262_144).flags(),
                         ["-np", "1", "--kv-unified-per-slot", "262144"])

    def test_cli_refuses_512k_without_the_output_change_flag(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            rc = plan_run.main(["--ctx", "300000"])
        self.assertEqual(rc, 2)
        self.assertIn("changes sampled ids", err.getvalue())

    def test_cli_emits_the_512k_plan_when_allowed(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan_run.main(["--ctx", "524288", "--allow-output-change"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("--rope-scale", out)
        self.assertIn("-fa on", out)
        self.assertEqual(out.splitlines()[0].count("-fa "), 1)   # slot plan owns it

    # -- C: four 256K slots (ADR-0027) -------------------------------------
    def test_four_slots_at_256k_are_behind_both_flags(self):
        # ids and concurrency are separate knobs: --allow-output-change permits FA,
        # --slots 4 is what asks for four of them
        self.assertEqual(planner.slot_plan(262_144).slots, 1)          # default: one request
        self.assertEqual(planner.slot_plan(262_144, allow_output_change=True).slots, 1)
        plan = planner.slot_plan(262_144, allow_output_change=True, slots=4)
        self.assertEqual(plan.slots, 4)
        self.assertEqual(plan.ctx_per_slot, 262_144)
        self.assertEqual(plan.fa, "on")
        self.assertTrue(plan.changes_output())

    def test_four_slots_at_256k_flags(self):
        plan = planner.slot_plan(262_144, allow_output_change=True, slots=4)
        self.assertEqual(plan.flags(),
                         ["-np", "4", "--kv-unified-per-slot", "262144", "-fa", "on"])

    def test_no_id_preserving_four_slot_plan_at_256k(self):
        # C1 measured this exact shape dying while allocating the pp compute buffer.
        for p in planner.SLOT_PLANS:
            self.assertFalse(p.slots == 4 and p.ctx_per_slot == 262_144 and p.fa == "off")

    def test_pool_still_follows_the_request_when_allowed(self):
        self.assertEqual(planner.slot_plan(65_536, allow_output_change=True).ctx_per_slot,
                         65_536)

    def test_cli_sizes_the_pool_to_the_request(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan_run.main(["--ctx", "262144", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual((payload["slots"], payload["output_identical"]), (1, True))

    def test_cli_offers_four_slots_with_both_flags(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan_run.main(["--ctx", "262144", "--slots", "4",
                                "--allow-output-change", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["slots"], 4)
        self.assertFalse(payload["output_identical"])
        self.assertIn("-fa", payload["flags"])

if __name__ == "__main__":
    unittest.main()








