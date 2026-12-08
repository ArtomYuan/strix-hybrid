"""S1 serving layer: routing rules, cache decisions, serialization, eviction.

Everything is exercised against an in-process fake llama-server (stdlib
`http.server`), so these tests need no model and no network. Temp dirs go through
`tempfile` and are removed in `tearDown` (on this Windows box `gettempdir()` resolves
to the working directory, so an un-cleaned test would leave `serve-*` behind).
"""
from __future__ import annotations

import json
import io
import os
import shutil
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request

from engine.cli import plan_run
from engine.cli import serve as serve_cli
from engine.serve.kvstore import Fingerprint, KvDiskStore
from engine.serve.router import QueueFull, Router, SlotTimeout
from engine.serve.upstream import Upstream

FP = Fingerprint(model_sha256="m" * 64, build_id="b1-79c69f4", ctx=262144, kv_type="f16")


class FakeLlama:
    """Minimal llama-server: /health, /completion, /slots/0?action=save|restore."""

    def __init__(self, save_dir: str, restore_fails: bool = False, work_s: float = 0.0,
                 total_slots: int = 1, n_ctx: int = 262144, stream_n: int = 4,
                 stream_timings: bool = True, stream_stall_s: float = 0.0,
                 stream_drop_after: int = -1, stream_gap_s: float = 0.0):
        self.save_dir = save_dir
        self.restore_fails = restore_fails
        self.work_s = work_s
        self.total_slots = total_slots
        self.n_ctx = n_ctx
        self.stream_n = stream_n
        self.stream_timings = stream_timings
        self.stream_stall_s = stream_stall_s
        self.stream_drop_after = stream_drop_after
        self.stream_gap_s = stream_gap_s
        self.stream_opens = 0
        self.stream_cut = False          # the client closed while we were still writing
        self.calls = []
        self.restored = False
        self.inflight = 0
        self.max_inflight = 0
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, payload):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith("/health"):
                    return self._send(200, {"status": "ok"})
                if self.path.startswith("/props"):
                    return self._send(200, {"build": "test", "total_slots": fake.total_slots,
                                            "default_generation_settings":
                                                {"n_ctx": fake.n_ctx}})
                return self._send(404, {})

            def _stream(self):
                """SSE like the real build: `data: {...}\\n\\n` frames, last one `stop: true`."""
                with fake._lock:
                    fake.stream_opens += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()            # no Content-Length: the body ends on close
                if fake.stream_stall_s:
                    time.sleep(fake.stream_stall_s)     # quiet, like a long prefill
                try:
                    for i in range(fake.stream_n):
                        if fake.stream_drop_after == i:
                            return                    # upstream died mid-stream
                        frame = {"index": 0, "content": "tok%d" % i, "stop": False,
                                 "id_slot": -1, "tokens_predicted": i + 1,
                                 "tokens_evaluated": 7316}
                        self.wfile.write(("data: %s\n\n" % json.dumps(frame)).encode())
                        self.wfile.flush()
                        if fake.stream_gap_s:
                            time.sleep(fake.stream_gap_s)
                    last = {"index": 0, "content": "", "stop": True, "id_slot": 0,
                            "tokens_predicted": fake.stream_n, "tokens_evaluated": 7316}
                    if fake.stream_timings:
                        last["timings"] = {"prompt_n": 7316, "predicted_n": fake.stream_n,
                                           "prompt_ms": 10.0 * 7316,
                                           "predicted_ms": 100.0 * fake.stream_n}
                    self.wfile.write(("data: %s\n\n" % json.dumps(last)).encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    with fake._lock:
                        fake.stream_cut = True

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b"{}"
                payload = json.loads(raw.decode() or "{}")
                name = os.path.basename(self.path.split("?")[0])
                if self.path.startswith("/slots/"):
                    action = "restore" if "action=restore" in self.path else "save"
                    with fake._lock:
                        fake.calls.append((action, payload.get("filename")))
                    path = os.path.join(fake.save_dir, payload.get("filename") or "x")
                    if action == "save":
                        os.makedirs(fake.save_dir, exist_ok=True)
                        with open(path, "wb") as fh:
                            fh.write(b"kv" * 1024)
                        return self._send(200, {"filename": payload.get("filename")})
                    if fake.restore_fails or not os.path.exists(path):
                        return self._send(400, {"error": "no such slot"})
                    fake.restored = True
                    return self._send(200, {"filename": payload.get("filename")})
                if self.path.startswith("/completion"):
                    if payload.get("stream") is True:
                        return self._stream()
                    with fake._lock:
                        fake.inflight += 1
                        fake.max_inflight = max(fake.max_inflight, fake.inflight)
                        fake.calls.append(("completion", payload))
                    try:
                        if fake.work_s:
                            time.sleep(fake.work_s)
                        with fake._lock:
                            prompt_n = 4 if fake.restored else 7316
                            fake.restored = False
                        return self._send(200, {"content": "ok", "tokens": [1, 2, 3],
                                                "timings": {"prompt_n": prompt_n,
                                                            "predicted_n": 16,
                                                            "prompt_ms": 10.0 * prompt_n}})
                    finally:
                        with fake._lock:
                            fake.inflight -= 1
                return self._send(404, {})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return "http://127.0.0.1:%d" % self.port

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def actions(self):
        return [a for a, _ in self.calls]


class ServeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="serve-")
        self.state = os.path.join(self.tmp, "index.json")
        self.saves = os.path.join(self.tmp, "slots")
        os.makedirs(self.saves, exist_ok=True)
        self.fakes = []

    def tearDown(self):
        for f in self.fakes:
            f.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- helpers ----------------------------------------------------------
    def fake(self, **kw):
        f = FakeLlama(self.saves, **kw)
        self.fakes.append(f)
        return f

    def router(self, fakes, budget=1 << 30, fp=FP, local=True, slots=1):
        ups = [Upstream(name="n%d" % i, base_url=f.url, save_dir=self.saves, local=local,
                        slots=slots)
               for i, f in enumerate(fakes)]
        stores = {u.name: KvDiskStore(u.name, self.saves, self.state, budget, local=local)
                  for u in ups}
        return Router(upstreams=ups, fingerprint=fp, stores=stores, health_ttl_s=0.0)

    # -- tests ------------------------------------------------------------
    def test_key_depends_on_document_and_fingerprint(self):
        a = KvDiskStore.key(FP, "doc-1")
        b = KvDiskStore.key(FP, "doc-2")
        c = KvDiskStore.key(Fingerprint(FP.model_sha256, FP.build_id, FP.ctx, "q8_0"), "doc-1")
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 64)

    def test_least_pending_picks_the_idle_backend(self):
        f0, f1 = self.fake(), self.fake()
        r = self.router([f0, f1])
        r.upstreams[0].pending = 3
        self.assertEqual(r.pick().name, "n1")

    def test_document_sticks_to_one_backend(self):
        f0, f1 = self.fake(), self.fake()
        r = self.router([f0, f1])
        first = r.pick("doc-a").name
        for _ in range(5):
            self.assertEqual(r.pick("doc-a").name, first)

    def test_first_request_saves_and_reports_miss(self):
        f = self.fake()
        r = self.router([f])
        resp = r.handle_completion({"prompt": "x", "n_predict": 16}, doc_id="doc-1")
        self.assertFalse(resp["engine_cache"]["hit"])
        self.assertTrue(resp["engine_cache"]["saved"])
        self.assertIn("save", f.actions())
        self.assertNotIn("restore", f.actions())

    def test_second_request_restores_and_skips_save(self):
        f = self.fake()
        r = self.router([f])
        r.handle_completion({"prompt": "x", "n_predict": 16}, doc_id="doc-1")
        resp = r.handle_completion({"prompt": "x+q2", "n_predict": 16}, doc_id="doc-1")
        self.assertTrue(resp["engine_cache"]["hit"])
        self.assertNotIn("saved", resp["engine_cache"])
        self.assertEqual(resp["timings"]["prompt_n"], 4)      # only the new tail
        self.assertEqual(f.actions().count("restore"), 1)

    def test_broken_cache_file_falls_back_to_a_miss(self):
        f = self.fake()
        r = self.router([f])
        r.handle_completion({"prompt": "x"}, doc_id="doc-1")
        f.restore_fails = True
        resp = r.handle_completion({"prompt": "x+q2"}, doc_id="doc-1")
        self.assertFalse(resp["engine_cache"]["hit"])
        self.assertTrue(resp["engine_cache"]["saved"])

    def test_fingerprint_change_invalidates(self):
        f = self.fake()
        r = self.router([f])
        r.handle_completion({"prompt": "x"}, doc_id="doc-1")
        r.fingerprint = Fingerprint(FP.model_sha256, "other-build", FP.ctx, FP.kv_type)
        resp = r.handle_completion({"prompt": "x+q2"}, doc_id="doc-1")
        self.assertFalse(resp["engine_cache"]["hit"])

    def test_one_inflight_request_per_backend(self):
        f = self.fake(work_s=0.2)
        r = self.router([f])
        threads = [threading.Thread(target=r.handle_completion, kwargs={"payload": {"prompt": "x"}})
                   for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(f.max_inflight, 1)

    def test_payload_is_forwarded_with_cache_prompt_forced(self):
        f = self.fake()
        r = self.router([f])
        r.handle_completion({"prompt": "x", "temperature": 0, "cache_prompt": False,
                             "n_predict": 8}, doc_id="doc-1")
        body = [p for a, p in f.calls if a == "completion"][0]
        self.assertTrue(body["cache_prompt"])
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["n_predict"], 8)
        self.assertEqual(body["prompt"], "x")

    def test_no_doc_id_never_touches_the_cache(self):
        f = self.fake()
        r = self.router([f])
        resp = r.handle_completion({"prompt": "x"})
        self.assertFalse(resp["engine_cache"]["hit"])
        self.assertNotIn("save", f.actions())
        self.assertNotIn("restore", f.actions())

    def test_budget_evicts_the_oldest_entry_and_its_file(self):
        store = KvDiskStore("n0", self.saves, self.state, budget_bytes=2048, local=True)
        for doc in ("d1", "d2", "d3"):
            key = store.key(FP, doc)
            with open(store.path(key), "wb") as fh:
                fh.write(b"x" * 1024)
            store.remember(key, store.filename(key), doc, FP)
            store.touch(key)
            time.sleep(0.01)
        removed = store.evict()
        self.assertTrue(removed)
        self.assertLessEqual(store.total_bytes(), 2048)
        self.assertFalse(os.path.exists(store.path(removed[0])))

    def test_remote_node_refuses_a_save_past_its_budget(self):
        # 7.61 GB is one 256K slot (e3/kvcache256). A remote node cannot delete files, so a
        # save it cannot reclaim must be refused rather than left on the disk unreferenced.
        f = self.fake()
        r = self.router([f], budget=1024, local=False)
        resp = r.handle_completion({"prompt": "x"}, doc_id="doc-1")
        self.assertFalse(resp["engine_cache"]["saved"])
        self.assertIn("remote node cannot evict", resp["engine_cache"]["save_refused"])
        self.assertNotIn("save", f.actions())
        self.assertEqual(r.stats()["cache"]["n0"]["entries"], 0)

    def test_remote_node_still_saves_when_it_fits(self):
        f = self.fake()
        r = self.router([f], budget=1 << 30, local=False)
        resp = r.handle_completion({"prompt": "x"}, doc_id="doc-1")
        self.assertTrue(resp["engine_cache"]["saved"])
        self.assertIn("save", f.actions())

    def test_remote_evict_keeps_the_record_instead_of_orphaning_the_file(self):
        store = KvDiskStore("n0", self.saves, self.state, budget_bytes=1024, local=False)
        for doc in ("d1", "d2"):
            key = store.key(FP, doc)
            store.remember(key, store.filename(key), doc, FP, n_tokens=4096)
        self.assertTrue(store.over_budget())
        self.assertEqual(store.evict(), [])              # nothing can be freed remotely
        self.assertEqual(store.stats()["entries"], 2)   # and the index still knows them
        self.assertTrue(store.stats()["over_budget"])

    def test_stats_report_each_node(self):
        f = self.fake()
        r = self.router([f])
        r.handle_completion({"prompt": "x"}, doc_id="doc-1")
        st = r.stats()
        self.assertEqual(st["cache"]["n0"]["entries"], 1)
        self.assertEqual(st["documents"], 1)
        self.assertTrue(st["upstreams"][0]["alive"])

    # -- S3: slots ---------------------------------------------------------
    def test_two_slots_serve_two_requests_at_once(self):
        f = self.fake(work_s=0.25)
        r = self.router([f], slots=2)
        threads = [threading.Thread(target=r.handle_completion, kwargs={"payload": {"prompt": "x"}})
                   for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(f.max_inflight, 2)

    def test_slot_preference_follows_the_shared_prefix(self):
        f = self.fake()
        r = self.router([f], slots=2)
        head = "A" * 200
        r.handle_completion({"prompt": head})
        resp = r.handle_completion({"prompt": head + "B"})
        self.assertEqual(resp["engine_cache"]["slot"], 0)
        body = [p for a, p in f.calls if a == "completion"][-1]
        self.assertEqual(body["id_slot"], 0)

    def test_second_slot_is_used_when_the_first_holds_another_prefix(self):
        f = self.fake()
        r = self.router([f], slots=2)
        r.handle_completion({"prompt": "A" * 200})
        resp = r.handle_completion({"prompt": "B" * 200})
        self.assertEqual(resp["engine_cache"]["slot"], 1)
        self.assertIsNone(r.prefer_slot(r.upstreams[0], "C" * 10))

    def test_short_request_overtakes_a_waiting_long_one(self):
        f = self.fake(work_s=0.2)
        r = self.router([f], slots=1)
        order = []
        lock = threading.Lock()

        def run(tag, payload):
            r.handle_completion(payload)
            with lock:
                order.append(tag)

        t1 = threading.Thread(target=run, args=("long0", {"prompt": "A" * 40_000}))
        t1.start()
        time.sleep(0.05)
        t2 = threading.Thread(target=run, args=("long1", {"prompt": "B" * 40_000}))
        t2.start()
        time.sleep(0.05)
        t3 = threading.Thread(target=run, args=("short", {"prompt": "C"}))
        t3.start()
        for t in (t1, t2, t3):
            t.join()
        self.assertEqual(order[0], "long0")
        self.assertEqual(order[1], "short")

    def test_stats_report_slot_state(self):
        f = self.fake()
        r = self.router([f], slots=2)
        r.handle_completion({"prompt": "hello"})
        up = r.stats()["upstreams"][0]
        self.assertEqual(up["slots"], 2)
        self.assertEqual(up["busy"], 0)
        self.assertEqual(up["slot_prompt_chars"], [5, 0])

    def test_restore_lands_in_the_chosen_slot(self):
        f = self.fake()
        r = self.router([f], slots=2)
        r.handle_completion({"prompt": "x"}, doc_id="doc-1")
        r.handle_completion({"prompt": "y"}, doc_id="doc-2")
        r.handle_completion({"prompt": "x2"}, doc_id="doc-1")
        self.assertIn("restore", f.actions())

    def test_short_request_prefers_the_box_without_a_long_prefill(self):
        f0, f1 = self.fake(), self.fake()
        r = self.router([f0, f1])
        r.upstreams[0].pending, r.upstreams[0].long_pending = 1, 1
        r.upstreams[1].pending, r.upstreams[1].long_pending = 2, 0
        self.assertEqual(r.pick(short=True).name, "n1")
        self.assertEqual(r.pick(short=False).name, "n0")


class PlanSeamTest(unittest.TestCase):
    """serve.json carries a plan, and the backend is asked to confirm it before serving."""

    def setUp(self):
        self.fakes = []

    def tearDown(self):
        for f in self.fakes:
            f.close()

    def fake(self, **kw):
        f = FakeLlama(tempfile.mkdtemp(prefix="plan-"), **kw)
        self.fakes.append(f)
        return f

    def cfg(self, url, **upstream):
        ups = {"name": "host-a", "url": url}
        ups.update(upstream)
        return {"fingerprint": {"model_sha256": "m" * 64, "build_id": "b1-79c69f4",
                                "ctx": 262144, "kv_type": "f16"},
                "cache": {}, "upstreams": [ups]}

    def test_plan_drives_the_slot_pool_and_shows_in_stats(self):
        f = self.fake(total_slots=4, n_ctx=262144)
        r = serve_cli.build_router(self.cfg(f.url, plan={"slots": 4, "ctx_per_slot": 262144,
                                                        "fa": "on"}))
        self.assertEqual(r.upstreams[0].slots, 4)
        stats = r.stats()["upstreams"][0]
        self.assertEqual(stats["plan"], {"slots": 4, "ctx_per_slot": 262144, "fa": "on"})
        self.assertEqual(serve_cli.check_plans(r), ([], []))

    def test_plan_is_refused_when_the_backend_disagrees(self):
        f = self.fake(total_slots=2, n_ctx=131072)
        r = serve_cli.build_router(self.cfg(f.url, plan={"slots": 4, "ctx_per_slot": 262144,
                                                        "fa": "on"}))
        mismatches, unreachable = serve_cli.check_plans(r)
        self.assertEqual(unreachable, [])
        self.assertEqual(len(mismatches), 2)          # slot count and per-slot context
        self.assertIn("4 slots", mismatches[0])
        self.assertIn("262144", mismatches[1])

    def test_a_down_backend_is_a_warning_not_a_refusal(self):
        # S4 A4: the router is meant to route around a dead box, so an unreachable backend
        # must not stop the process -- only an answering-but-different one does.
        r = serve_cli.build_router(self.cfg("http://127.0.0.1:1",
                                           plan={"slots": 1, "ctx_per_slot": 262144}))
        mismatches, unreachable = serve_cli.check_plans(r)
        self.assertEqual(mismatches, [])
        self.assertEqual(len(unreachable), 1)
        self.assertIn("not verified", unreachable[0])

    def test_a_bare_slots_integer_is_still_accepted(self):
        f = self.fake(total_slots=2)
        r = serve_cli.build_router(self.cfg(f.url, slots=2))
        self.assertEqual(r.upstreams[0].slots, 2)
        self.assertIsNone(r.upstreams[0].plan)
        self.assertEqual(serve_cli.check_plans(r), ([], []))   # nothing to verify

    def test_a_malformed_plan_is_a_config_error(self):
        with self.assertRaises(ValueError):
            serve_cli.build_router(self.cfg("http://127.0.0.1:1",
                                            plan={"slots": 4, "n_ctx": 262144}))
        with self.assertRaises(ValueError):
            serve_cli.build_router(self.cfg("http://127.0.0.1:1",
                                            plan={"slots": 0, "ctx_per_slot": 262144}))
        with self.assertRaises(ValueError):
            serve_cli.build_router(self.cfg("http://127.0.0.1:1",
                                            plan={"slots": 1, "ctx_per_slot": 262144,
                                                  "fa": "maybe"}))

    def test_props_without_the_fields_is_unverified_not_a_mismatch(self):
        # An older build that does not report total_slots must not look like a wrong plan.
        f = self.fake(total_slots=None, n_ctx=None)
        r = serve_cli.build_router(self.cfg(f.url, plan={"slots": 4, "ctx_per_slot": 262144}))
        mismatches, unreachable = serve_cli.check_plans(r)
        self.assertEqual(mismatches, [])
        self.assertEqual(len(unreachable), 2)
        self.assertTrue(any("total_slots" in w for w in unreachable))
        self.assertTrue(any("n_ctx" in w for w in unreachable))

    def test_main_exits_nonzero_before_listening_on_a_mismatch(self):
        f = self.fake(total_slots=2)
        path = os.path.join(tempfile.mkdtemp(prefix="plan-cfg-"), "serve.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.cfg(f.url, plan={"slots": 4, "ctx_per_slot": 262144}), fh)
        err = io.StringIO()
        with redirect_stderr(err):
            rc = serve_cli.main(["--config", path])
        self.assertEqual(rc, 2)              # refuses, and never binds a port
        self.assertIn("plan mismatch", err.getvalue())

    # -- the writer half: plan_run --serve-config (ADR-0028 appendix) ---------
    def base_file(self, url="http://127.0.0.1:28471", upstreams=1):
        ups = [{"name": "host-%d" % i, "url": url if i == 0 else "http://127.0.0.1:%d" % (28472 + i),
                "slots": 2} for i in range(upstreams)]
        cfg = {"listen": {"host": "127.0.0.1", "port": 28473},
               "fingerprint": {"model_sha256": "m" * 64, "build_id": "b1-79c69f4",
                               "ctx": 262144, "kv_type": "f16"},
               "cache": {}, "upstreams": ups}
        d = tempfile.mkdtemp(prefix="base-")
        path = os.path.join(d, "serve.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        return path, d

    def write_plan(self, base, out, *args):
        with redirect_stdout(io.StringIO()):
            return plan_run.main(list(args) + ["--base", base, "--serve-config", out])

    def test_serve_config_carries_the_plan_and_drops_the_bare_slots(self):
        base, d = self.base_file(upstreams=2)
        out = os.path.join(d, "out.json")
        rc = self.write_plan(base, out, "--ctx", "262144", "--slots", "4",
                             "--allow-output-change")
        self.assertEqual(rc, 0)
        with open(out, encoding="utf-8") as fh:
            cfg = json.load(fh)
        want = {"slots": 4, "ctx_per_slot": 262144, "fa": "on"}
        for u in cfg["upstreams"]:
            self.assertNotIn("slots", u)
            self.assertEqual(u["plan"], want)
        # the writer's output is exactly what the reader reads
        r = serve_cli.build_router(cfg)
        self.assertEqual([u.slots for u in r.upstreams], [4, 4])
        self.assertEqual([u.plan for u in r.upstreams], [want, want])

    def test_written_config_passes_the_startup_check_when_the_backend_agrees(self):
        f = self.fake(total_slots=1, n_ctx=262144)
        base, d = self.base_file(url=f.url)
        out = os.path.join(d, "out.json")
        self.assertEqual(self.write_plan(base, out, "--ctx", "235885"), 0)
        with open(out, encoding="utf-8") as fh:
            r = serve_cli.build_router(json.load(fh))
        self.assertEqual(serve_cli.check_plans(r), ([], []))

    def test_written_config_is_refused_when_the_backend_disagrees(self):
        f = self.fake(total_slots=2, n_ctx=131072)
        base, d = self.base_file(url=f.url)
        out = os.path.join(d, "out.json")
        self.assertEqual(self.write_plan(base, out, "--ctx", "262144", "--slots", "4",
                                         "--allow-output-change"), 0)
        with open(out, encoding="utf-8") as fh:
            r = serve_cli.build_router(json.load(fh))
        mismatches, unreachable = serve_cli.check_plans(r)
        self.assertEqual(unreachable, [])
        self.assertEqual(len(mismatches), 2)

    def test_rope_plan_is_never_written(self):
        base, d = self.base_file()
        out = os.path.join(d, "out.json")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            rc = plan_run.main(["--ctx", "300000", "--allow-output-change",
                                "--base", base, "--serve-config", out])
        self.assertEqual(rc, 2)
        self.assertIn("RoPE", err.getvalue())
        self.assertFalse(os.path.exists(out))

    def test_base_and_serve_config_must_come_together(self):
        base, d = self.base_file()
        out = os.path.join(d, "out.json")
        with self.assertRaises(SystemExit):
            plan_run.main(["--ctx", "131072", "--serve-config", out])
        with self.assertRaises(SystemExit):
            plan_run.main(["--ctx", "131072", "--base", base])
        self.assertFalse(os.path.exists(out))

class StreamTest(unittest.TestCase):
    """SSE forwarding: bytes out unchanged, slot released, cancel reaches the backend."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="stream-")
        self.state = os.path.join(self.tmp, "index.json")
        self.saves = os.path.join(self.tmp, "slots")
        os.makedirs(self.saves, exist_ok=True)
        self.fakes = []
        self.servers = []
        self._beat = serve_cli.Handler.beat_s
        serve_cli.Handler.beat_s = 15.0

    def tearDown(self):
        serve_cli.Handler.beat_s = self._beat
        for s in self.servers:
            s.shutdown()
            s.server_close()
        for f in self.fakes:
            f.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- helpers ----------------------------------------------------------
    def fake(self, **kw):
        f = FakeLlama(self.saves, **kw)
        self.fakes.append(f)
        return f

    def router(self, fakes, budget=1 << 30, local=True, slots=1):
        ups = [Upstream(name="n%d" % i, base_url=f.url, save_dir=self.saves,
                        local=local, slots=slots) for i, f in enumerate(fakes)]
        stores = {u.name: KvDiskStore(u.name, self.saves, self.state, budget, local=local)
                  for u in ups}
        return Router(upstreams=ups, fingerprint=FP, stores=stores, health_ttl_s=0.0)

    def serve(self, router, beat_s=15.0):
        serve_cli.Handler.router = router
        serve_cli.Handler.beat_s = beat_s
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve_cli.Handler)
        self.servers.append(httpd)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd.server_address[1]

    def post_stream(self, port, timeout=30):
        body = json.dumps({"prompt": "x", "stream": True}).encode()
        req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=body,
                                     method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("content-type"), resp.read()

    # -- tests ------------------------------------------------------------
    def test_frames_are_forwarded_unchanged_and_the_slot_is_released(self):
        f = self.fake(stream_n=3)
        r = self.router([f])
        out = b"".join(r.stream_completion({"prompt": "x", "stream": True}))
        self.assertEqual(out.count(b"data: "), 4)          # 3 tokens + the final frame
        self.assertIn(b'"stop": true', out)
        st = r.stats()
        self.assertEqual(st["upstreams"][0]["busy"], 0)    # slot released
        self.assertEqual(st["counters"]["streams"], 1)
        self.assertEqual(st["counters"]["requests"], 1)

    def test_cancel_closes_the_upstream_and_releases_the_slot(self):
        f = self.fake(stream_n=5, stream_gap_s=0.2)
        r = self.router([f])
        gen = r.stream_completion({"prompt": "x", "stream": True})
        next(gen)                       # one frame, the fake is still writing the rest
        gen.close()                     # client hung up
        deadline = time.time() + 5.0
        while time.time() < deadline and not f.stream_cut:
            time.sleep(0.05)
        self.assertTrue(f.stream_cut)   # the upstream saw the connection close
        st = r.stats()
        self.assertEqual(st["upstreams"][0]["busy"], 0)
        self.assertEqual(st["counters"]["aborted"], 1)

    def test_stream_saves_the_slot_after_the_final_frame(self):
        f = self.fake(stream_n=2)
        r = self.router([f])
        b"".join(r.stream_completion({"prompt": "x", "stream": True}, doc_id="doc-1"))
        self.assertIn("save", f.actions())
        st = r.stats()
        self.assertEqual(st["cache"]["n0"]["entries"], 1)
        self.assertEqual(st["counters"]["cache_saved"], 1)

    def test_stream_without_timings_refuses_to_save(self):
        # no timings -> the router cannot size the slot, so it must not pretend to have saved
        f = self.fake(stream_n=2, stream_timings=False)
        r = self.router([f])
        b"".join(r.stream_completion({"prompt": "x", "stream": True}, doc_id="doc-1"))
        self.assertNotIn("save", f.actions())
        st = r.stats()
        self.assertEqual(st["cache"]["n0"]["entries"], 0)
        self.assertEqual(st["counters"]["cache_refused"], 1)

    def test_truncated_upstream_does_not_hang_or_leak(self):
        f = self.fake(stream_n=4, stream_drop_after=2)
        r = self.router([f])
        out = b"".join(r.stream_completion({"prompt": "x", "stream": True}, doc_id="doc-1"))
        self.assertEqual(out.count(b"data: "), 2)          # what arrived, nothing invented
        self.assertEqual(r.stats()["upstreams"][0]["busy"], 0)
        self.assertEqual(r.stats()["cache"]["n0"]["entries"], 0)

    def test_sse_headers_and_body_through_the_http_server(self):
        f = self.fake(stream_n=2)
        r = self.router([f])
        port = self.serve(r, beat_s=0.0)
        status, ctype, body = self.post_stream(port)
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "text/event-stream")
        self.assertEqual(body.count(b"data: "), 3)          # 2 tokens + final

    def test_beats_fill_a_silence_longer_than_the_interval(self):
        # a 235K prefill is silent for 19 minutes; silence is what kills the client
        f = self.fake(stream_n=1, stream_stall_s=0.6)
        r = self.router([f])
        port = self.serve(r, beat_s=0.1)
        status, ctype, body = self.post_stream(port)
        self.assertEqual(status, 200)
        self.assertGreaterEqual(body.count(b": beat"), 2)

    def test_a_beat_that_is_almost_due_fires_instead_of_waiting_a_whole_cycle(self):
        # The M1 leg measured a 9.884 s gap against a 5 s beat: a beat that came due a
        # fraction early was skipped, and the next one waited a full interval. A skipped
        # beat doubles the silence, which is exactly what the beat exists to prevent.
        got = []
        beat = serve_cli._Beat(lambda d: got.append(time.time()), 0.2)
        beat._last = time.time() - 0.18          # due in 0.02 s
        start = time.time()
        beat.start()
        time.sleep(0.12)
        beat.stop()
        self.assertEqual(len(got), 1, "a nearly-due beat must fire, not defer a whole cycle")
        self.assertLess(got[0] - start, 0.15)

    def test_a_dead_client_during_silence_aborts_the_upstream(self):
        # The bug this covers: with no bytes flowing, only the beat notices the client is
        # gone -- and closing our socket never tells llama-server to stop prefilling.
        f = self.fake(stream_n=1, stream_stall_s=1.0)
        r = self.router([f])
        port = self.serve(r, beat_s=0.1)
        body = json.dumps({"prompt": "x", "stream": True}).encode()
        req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=body,
                                     method="POST",
                                     headers={"Content-Type": "application/json"})
        resp = urllib.request.urlopen(req, timeout=10)
        time.sleep(0.25)          # headers arrived; the fake is still quiet
        resp.close()              # client vanishes mid-silence
        deadline = time.time() + 8.0
        while time.time() < deadline and not f.stream_cut:
            time.sleep(0.05)
        self.assertTrue(f.stream_cut)                      # upstream was aborted
        st = r.stats()
        self.assertEqual(st["upstreams"][0]["busy"], 0)
        self.assertEqual(st["counters"]["aborted"], 1)


class OverloadTest(unittest.TestCase):
    """A request that cannot be served gets a definite answer, not a hang."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="busy-")
        self.state = os.path.join(self.tmp, "index.json")
        self.saves = os.path.join(self.tmp, "slots")
        os.makedirs(self.saves, exist_ok=True)
        self.fakes = []
        self.servers = []
        self._beat = serve_cli.Handler.beat_s
        serve_cli.Handler.beat_s = 15.0

    def tearDown(self):
        serve_cli.Handler.beat_s = self._beat
        for s in self.servers:
            s.shutdown()
            s.server_close()
        for f in self.fakes:
            f.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def router(self, work_s=0.8, queue_max=8, queue_timeout_s=0.15):
        f = FakeLlama(self.saves, work_s=work_s)
        self.fakes.append(f)
        up = Upstream(name="n0", base_url=f.url, save_dir=self.saves, local=True, slots=1)
        store = KvDiskStore("n0", self.saves, self.state, 1 << 30, local=True)
        return Router(upstreams=[up], fingerprint=FP, stores={"n0": store}, health_ttl_s=0.0,
                      queue_max=queue_max, queue_timeout_s=queue_timeout_s)

    def hold_the_only_slot(self, r):
        th = threading.Thread(target=lambda: r.handle_completion({"prompt": "hold"}), daemon=True)
        th.start()
        time.sleep(0.15)          # let it take the slot before anyone else asks
        return th

    def serve(self, router):
        serve_cli.Handler.router = router
        serve_cli.Handler.beat_s = 0.0
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve_cli.Handler)
        self.servers.append(httpd)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd.server_address[1]

    def post(self, port, stream):
        body = json.dumps({"prompt": "second", "stream": stream}).encode()
        req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=body,
                                     method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), exc.read()

    def test_waiting_for_a_slot_ends_in_slot_timeout(self):
        r = self.router()
        th = self.hold_the_only_slot(r)
        with self.assertRaises(SlotTimeout):
            r.handle_completion({"prompt": "second"})
        th.join(5)
        self.assertEqual(r.stats()["counters"]["rejected_timeout"], 1)

    def test_a_full_queue_is_refused_without_waiting(self):
        r = self.router(queue_max=1, queue_timeout_s=5.0)
        th = self.hold_the_only_slot(r)
        waiter = threading.Thread(target=lambda: self._swallow(r), daemon=True)
        waiter.start()
        time.sleep(0.1)                       # it is now in the waiting line
        t0 = time.time()
        with self.assertRaises(QueueFull):
            r.handle_completion({"prompt": "third"})
        self.assertLess(time.time() - t0, 1.0, "a full queue must not wait for the timeout")
        th.join(5)
        waiter.join(10)
        self.assertEqual(r.stats()["counters"]["rejected_full"], 1)

    @staticmethod
    def _swallow(router):
        try:
            router.handle_completion({"prompt": "waiter"})
        except (QueueFull, SlotTimeout):
            pass

    def test_stream_answers_503_before_writing_an_sse_header(self):
        r = self.router()
        th = self.hold_the_only_slot(r)
        port = self.serve(r)
        status, headers, body = self.post(port, stream=True)
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("Content-Type"), "application/json")
        self.assertTrue(headers.get("Retry-After"))
        self.assertIn(b"retry_after_s", body)
        th.join(5)

    def test_non_stream_answers_503_with_retry_after(self):
        r = self.router()
        th = self.hold_the_only_slot(r)
        port = self.serve(r)
        status, headers, body = self.post(port, stream=False)
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("Retry-After") or headers.get("retry-after"), "1")
        th.join(5)

    def test_a_rejection_leaves_no_slot_behind(self):
        r = self.router()
        th = self.hold_the_only_slot(r)
        port = self.serve(r)
        self.post(port, stream=False)
        th.join(10)
        self.assertEqual(r.stats()["upstreams"][0]["busy"], 0)


if __name__ == "__main__":
    unittest.main()



