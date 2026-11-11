"""E3-min offline pieces: trace protocol validation, stats, hotness end-to-end.

All tests here run on a handcrafted PROTOCOL-V0 trace against the synthetic
fixture — they verify the plumbing that a REAL trace will flow through
(protocol strictness, layer/expert mapping to unit uids, measured-labeled
sidecar feeding plan+cache). The real olMoE trace still belongs to TASK-E3A;
until then E1b/E2 keep their synthetic labels (AGENTS.md §6).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

from engine.backend.adapter import LlamaCppAdapter
from engine.backend.trace import TraceError, build_hotness, read_trace, summarize
from engine.core.placement.cache import ExpertCache, run_trace
from engine.loader import gguf
from engine.loader.gsq_rco import units_of
from engine.tests import _fixture
from engine.tests.test_e0 import KV, TENSORS

UP_UID0 = "blk.0.ffn_up_exps.weight#expert0"
DOWN_UID7 = "blk.0.ffn_down_exps.weight#expert7"


def _lines():
    """16 routings on layer 0 (fixture has exactly one expert layer, 8 experts):
    expert 0 hot x8, expert 7 warm x4, others cold."""
    out = []
    for tok in range(16):
        picks = ([0] * 3 + [7]) if tok % 4 == 0 else [0, 1, 2]
        if tok in (3, 7, 11, 15):
            picks = [7, 3, 4]
        exps = [{"id": e, "w": 0.5} for e in sorted(set(picks))]
        out.append({"v": 0, "layer": 0, "token_pos": tok, "top_k": len(exps),
                    "experts": exps, "n_experts": 8})
    return out


class TraceProtocol(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="e3-")
        self.trace = os.path.join(self.dir, "trace.jsonl")
        with open(self.trace, "w", encoding="utf-8") as fh:
            for o in _lines():
                fh.write(json.dumps(o) + "\n")
        self.model = os.path.join(self.dir, "mixed.gguf")
        _fixture.write(self.model, TENSORS, KV)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_roundtrip_valid(self):
        t = read_trace(self.trace)
        self.assertEqual(len(t), 16)

    def test_rejects_bad_protocol(self):
        bad = os.path.join(self.dir, "bad.jsonl")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 9, "layer": 0, "token_pos": 0,
                                 "experts": [{"id": 0, "w": 1}], "n_experts": 8}) + "\n")
        self.assertRaises(TraceError, read_trace, bad)
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 0, "layer": 0, "token_pos": 0,
                                 "experts": [{"id": 88, "w": 1}], "n_experts": 8}) + "\n")
        self.assertRaises(TraceError, read_trace, bad)
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 0, "layer": 0, "token_pos": 0,
                                 "experts": [{"id": 1, "w": 1}], "top_k": 5,
                                 "n_experts": 8}) + "\n")
        self.assertRaises(TraceError, read_trace, bad)

    def test_hotness_maps_to_units_and_labels_measured(self):
        hot, stats = build_hotness(self.trace, self.model)
        self.assertEqual(stats["layers_traced"], 1)
        self.assertEqual(stats["layers_in_checkpoint"], 1)
        self.assertEqual(stats["layers_traced_unknown_to_checkpoint"], [])
        self.assertEqual(stats["layers_in_checkpoint_without_trace"], [])
        self.assertEqual(stats["traced_expert_ids_unknown_to_checkpoint"], 0)
        self.assertTrue(stats["trace_source"].startswith("measured:"))
        f = gguf.scan(self.model)
        ex = [u for u in units_of(f) if u.kind == "expert"]
        self.assertEqual(len(hot), len(ex))
        h_hot = hot[UP_UID0]
        h_cold = hot["blk.0.ffn_up_exps.weight#expert6"]
        h_warm = hot[DOWN_UID7]
        self.assertGreater(h_hot, h_warm)
        self.assertGreater(h_warm, h_cold)
        self.assertGreaterEqual(h_cold, 0.0)

    def test_measured_hotness_flows_through_cache_and_labels_trace(self):
        hot, stats = build_hotness(self.trace, self.model)
        f = gguf.scan(self.model)
        ex = [u for u in units_of(f, stats=hot) if u.kind == "expert"]
        # every expert unit carries the trace-derived hotness
        self.assertAlmostEqual(ex[0].hotness, hot[UP_UID0], places=6)
        # replay the SAME measured trace as an access sequence on the cache:
        seq = []
        for o in read_trace(self.trace):
            for e in o["experts"]:
                seq.append("blk.0.ffn_up_exps.weight#expert%d" % e["id"])
        st = run_trace(ExpertCache(2 * 688128, ex), seq, stats["trace_source"])
        self.assertEqual(st.hits + st.misses, len(seq))
        self.assertTrue(st.trace_source.startswith("measured:"))

    def test_summarize_counts(self):
        s = summarize(read_trace(self.trace))
        r0 = s["per_layer"][0]
        self.assertEqual(r0["layer"], 0)
        self.assertEqual(r0["routings"], 16)
        self.assertGreater(r0["expert_slots"], 0)
        self.assertLessEqual(r0["experts_for_90pct"], r0["n_experts"])


class AdapterContract(unittest.TestCase):
    def test_describe_and_sidecar(self):
        ad = LlamaCppAdapter(model_path="/home/user/models/olmoe.gguf", n_predict=64)
        d = ad.describe_run(trace_out="/home/user/out/trace.jsonl")
        self.assertEqual(d["env"]["MOE_TRACE"], "/home/user/out/trace.jsonl")
        self.assertIn("-m", d["argv"])
        self.assertTrue(d["argv_sh"].startswith("llama-cli"))
        self.assertTrue(ad.trace_sidecar_path("/home/user/out").endswith("trace_olmoe.jsonl"))
        self.assertGreaterEqual(len(ad.integration_checklist()), 4)

    def test_no_execution_claimed(self):
        d = LlamaCppAdapter(model_path="x.gguf").describe_run()
        self.assertIn("command composition only", d["note"])


if __name__ == "__main__":
    unittest.main()
