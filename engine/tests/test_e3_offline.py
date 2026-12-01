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


class SplitCheckpointHotness(unittest.TestCase):
    """ADR-0017 C2/C3 in code: a split checkpoint's first shard is metadata only,
    so hotness must resolve every shard — and a missing shard must fail loudly
    instead of reporting "no expert units".

    Naming mirrors llama.cpp: file names are 1-based (`-00001-of-00002.gguf`)
    while `split.no` is 0-based.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="e3split-")
        self.trace = os.path.join(self.dir, "trace.jsonl")
        with open(self.trace, "w", encoding="utf-8") as fh:
            for o in _lines():
                fh.write(json.dumps(o) + "\n")
        self.shard0 = os.path.join(self.dir, "model-00001-of-00002.gguf")
        self.shard1 = os.path.join(self.dir, "model-00002-of-00002.gguf")
        self._write_split(declared=len(TENSORS))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _write_split(self, declared, n_shards=2):
        for i in range(n_shards):
            kv = dict(KV)
            kv.update({"split.no": i, "split.count": n_shards,
                       "split.tensors.count": declared})
            tensors = [] if i == 0 else TENSORS      # shard 0 = metadata only, like llama.cpp
            _fixture.write(os.path.join(self.dir, "model-%05d-of-%05d.gguf" % (i + 1, n_shards)),
                           tensors, kv)

    def test_resolves_all_shards_and_maps_units(self):
        hot, stats = build_hotness(self.trace, self.shard0)
        self.assertEqual(stats["checkpoint_shards"], ["model-00001-of-00002.gguf",
                                                      "model-00002-of-00002.gguf"])
        self.assertEqual(stats["tensors_in_shards"], len(TENSORS))
        self.assertEqual(stats["layers_traced"], 1)
        self.assertIn(UP_UID0, hot)
        self.assertGreater(hot[UP_UID0], hot["blk.0.ffn_up_exps.weight#expert6"])

    def test_explicit_shard_list_also_works(self):
        hot, stats = build_hotness(self.trace, "%s,%s" % (self.shard0, self.shard1))
        self.assertEqual(len(stats["checkpoint_shards"]), 2)
        self.assertIn(UP_UID0, hot)

    def test_missing_shard_raises_before_mapping(self):
        os.remove(self.shard1)
        with self.assertRaises(TraceError) as cm:
            build_hotness(self.trace, self.shard0)
        self.assertIn("missing", str(cm.exception))
        self.assertIn("ADR-0017 C2", str(cm.exception))

    def test_tensor_arithmetic_must_close(self):
        self._write_split(declared=len(TENSORS) + 1)
        with self.assertRaises(TraceError) as cm:
            build_hotness(self.trace, self.shard0)
        self.assertIn("does not close", str(cm.exception))

    def test_single_file_checkpoint_still_works(self):
        single = os.path.join(self.dir, "single.gguf")
        _fixture.write(single, TENSORS, KV)
        hot, stats = build_hotness(self.trace, single)
        self.assertEqual(stats["checkpoint_shards"], ["single.gguf"])
        self.assertIn(UP_UID0, hot)


class RunSimMeasuredTrace(unittest.TestCase):
    """run_sim --trace-jsonl: a measured trace must replace the generator, be
    labelled `measured:`, and drive the SAME access sequence on every file."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="e3sim-")
        self.trace = os.path.join(self.dir, "trace.jsonl")
        with open(self.trace, "w", encoding="utf-8") as fh:
            for o in _lines():
                fh.write(json.dumps(o) + "\n")
        self.model = os.path.join(self.dir, "mixed.gguf")
        _fixture.write(self.model, TENSORS, KV)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _run(self, argv):
        from engine.cli import run_sim
        out = os.path.join(self.dir, "sim.json")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_sim.main(argv + ["--json", out])
        self.assertEqual(rc, 0)
        with open(out, "r", encoding="utf-8") as fh:
            return json.load(fh), buf.getvalue()

    def test_labels_measured_and_replays_same_sequence(self):
        data, text = self._run([self.model, "--trace-jsonl", self.trace,
                                "--budgets", "0.0006,0.0013"])
        self.assertTrue(data["trace_source"].startswith("measured:trace.jsonl"))
        self.assertIn("decisions=16", data["trace_source"])
        # every fixture expert hit is expanded to that expert's projections: the
        # trace has 16 decisions x top_k experts, each mapping to its units
        tracelen = {r["trace_len"] for r in data["rows"]}
        self.assertEqual(len(tracelen), 1, "budgets must not change the trace length")
        f = gguf.scan(self.model)
        ex = [u for u in units_of(f) if u.kind == "expert"]
        per = {}
        for u in ex:
            per.setdefault((u.layer, u.expert_index), []).append(u.uid)
        seq = [(o["layer"], e["id"]) for o in read_trace(self.trace) for e in o["experts"]]
        expect = sum(len(per[k]) for k in seq)
        self.assertEqual(tracelen.pop(), expect)
        self.assertEqual(expect // len(seq), 2, "fixture has 2 expert slabs (up, down) per expert")
        # the budget sweep must monotonically improve the byte hit rate
        rows = sorted(data["rows"], key=lambda r: r["budget_bytes"])
        self.assertLessEqual(rows[0]["hit_rate_bytes"], rows[-1]["hit_rate_bytes"])
        for r in data["rows"]:
            self.assertTrue(r["trace_source"].startswith("measured:"))
        self.assertNotIn("synthetic:", text)

    def test_rejects_unknown_layer(self):
        # a trace whose layer does not exist in the checkpoint maps to nothing
        bad = os.path.join(self.dir, "bad.jsonl")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 0, "layer": 7, "token_pos": 0, "top_k": 1,
                                 "experts": [{"id": 0, "w": 1.0}], "n_experts": 8}) + "\n")
        from engine.cli import run_sim
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = run_sim.main([self.model, "--trace-jsonl", bad, "--budgets", "0.001"])
        self.assertEqual(rc, 2)
        self.assertIn("maps to no unit", err.getvalue())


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
