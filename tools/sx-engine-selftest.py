#!/usr/bin/env python3
"""End-to-end self-test for sx-engine.py, run on `host-b`.

Drives one engine process over its JSON lines protocol and checks: input
validation, happy path, scheduler metrics, cooperative cancel (queued and
mid-prefill), queue overlap, duplicate ids, a mid-pipeline fault with cleanup,
SIGTERM drain, and the absence of temp files on `host-b`.

The engine is local to `host-b` now, so the only cross-machine checks are
negative ones: `host-as` must have no /tmp/engine_* and no
/tmp/layer*_out.bin. One extra check compares `sx-first-token` against the
HuggingFace reference (`tools/first-token.py`, which needs torch and therefore
runs on `host-as`) on the same NPU layer-27 hidden: top-5 membership and
argmax must match. Exact rank order 2/3 is not asserted because the int8
lm_head in the .sx and the fp16 HF lm_head disagree by more than the gap
between those two candidates (see phase_reference).

Usage: python3 tools/sx-engine-selftest.py [--fast]
--fast runs only validation + one real request.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ENGINE = os.path.join(HERE, "sx-engine.py")
MODEL = os.environ.get("SX_MODEL", "/home/user/models/Qwen3-1.7B-gptq-xpu.sx")
XCLBIN = os.environ.get("SX_XCLBIN", os.path.join(
    REPO, "bench/npu/xclbin/artifacts/wa1536_K512_N512_8c.xclbin"))
INSTS = os.environ.get("SX_INSTS", os.path.join(
    REPO, "bench/npu/xclbin/artifacts/wa1536_K512_N512_8c.bin"))
CACHE = os.environ.get("SX_PACK_CACHE", "/tmp/sx_pack_old")
A_HOST = os.environ.get("SX_A_HOST", "user@10.0.0.40")
A_HF_DIR = os.environ.get("SX_A_HF_DIR", "/home/user/models/Qwen3-1.7B")
A_PY = os.environ.get("SX_A_PY", "/home/user/xpu-venv/bin/python")
A_REPO = os.environ.get("SX_A_REPO", "/home/user/source/strix-hybrid")
LOGF = "/tmp/sx-engine-selftest.stderr"
LAYER27 = "/tmp/layer27_out.bin"

results = []
SINGLE = {"e2e": None}
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=10"]


def check(name, ok, detail=None):
    results.append((name, bool(ok), detail))
    text = "" if detail is None else " — " + str(detail)
    print(("PASS " if ok else "FAIL ") + name + text, flush=True)


def ssh(cmd, timeout=180):
    return subprocess.run(["ssh", "-n"] + SSH_OPTS + [A_HOST, "--", cmd],
                          capture_output=True, text=True, timeout=timeout)


class Engine:
    def __init__(self, env=None):
        e = dict(os.environ)
        e.update({"SX_PROGRESS": "1", "SX_MAX_QUEUE": "4"})
        e.update(env or {})
        self.log = open(LOGF, "a")
        self.p = subprocess.Popen([sys.executable, ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, bufsize=1, env=e)
        self.term = {}
        self.terms = []
        self.events = []
        self.cv = threading.Condition()
        self.dead = False
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.p.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            with self.cv:
                if obj.get("op") in ("metrics", "ping", "shutdown"):
                    self.events.append(obj)
                elif "status" in obj:
                    self.terms.append(obj)
                    if obj.get("id"):
                        self.term[obj["id"]] = obj
                else:
                    self.events.append(obj)
                self.cv.notify_all()
        with self.cv:
            self.dead = True
            self.cv.notify_all()

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def wait(self, rid, timeout=300):
        end = time.time() + timeout
        with self.cv:
            while rid not in self.term:
                left = end - time.time()
                if left <= 0 or self.dead:
                    return None
                self.cv.wait(min(left, 1.0))
            return self.term[rid]

    def wait_event(self, rid, stage, timeout=300):
        end = time.time() + timeout
        with self.cv:
            while True:
                for ev in self.events:
                    if ev.get("id") == rid and ev.get("stage") == stage:
                        return ev
                left = end - time.time()
                if left <= 0 or self.dead:
                    return None
                self.cv.wait(min(left, 1.0))

    def metrics(self, timeout=15):
        n = len([e for e in self.events if e.get("op") == "metrics"])
        self.send({"op": "metrics"})
        end = time.time() + timeout
        with self.cv:
            while time.time() < end:
                ms = [e for e in self.events if e.get("op") == "metrics"]
                if len(ms) > n:
                    return ms[-1]
                self.cv.wait(0.2)
        return None

    def errors(self, stage=None):
        with self.cv:
            return [t for t in self.terms
                    if t.get("status") == "error" and (stage is None or t.get("stage") == stage)]

    def wait_errors(self, stage, n=1, timeout=10):
        end = time.time() + timeout
        with self.cv:
            while time.time() < end:
                got = [t for t in self.terms
                       if t.get("status") == "error" and t.get("stage") == stage]
                if len(got) >= n:
                    return got
                self.cv.wait(0.1)
            return [t for t in self.terms
                    if t.get("status") == "error" and t.get("stage") == stage]

    def wait_terminal(self, rid, status, timeout=300):
        end = time.time() + timeout
        with self.cv:
            while True:
                for t in self.terms:
                    if t.get("id") == rid and t.get("status") == status:
                        return t
                left = end - time.time()
                if left <= 0 or self.dead:
                    return None
                self.cv.wait(min(left, 1.0))

    def shutdown(self, timeout=300):
        try:
            self.send({"op": "shutdown"})
            self.p.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
        try:
            return self.p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            return -9


def local_leftovers():
    """Engine scratch on `host-b`, the machine this test runs on."""
    return sorted(glob.glob("/tmp/engine_*") + glob.glob("/tmp/layer*_out.bin"))


def agent_leftovers():
    """Negative check: the request path must not touch `host-as`."""
    p = ssh("ls -d /tmp/engine_* /tmp/layer*_out.bin 2>/dev/null; true", timeout=60)
    return [x.strip() for x in p.stdout.splitlines() if x.strip()]


def _tok(model, text):
    p = subprocess.run([sys.executable, os.path.join(HERE, "sx-tokenizer.py"),
                        model, text], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        return None
    return json.loads(p.stdout)


def _run(argv, env=None, timeout=600):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                          env=env)


def _parse_first(out):
    """Parse both formats: our `top id id ...` and python's `top [id, id]`."""
    m = re.search(r"first_token\s+(\d+)", out)
    top = None
    mt = re.search(r"top((?: \d+)+)", out)
    if mt:
        top = [int(x) for x in mt.group(1).split()]
    else:
        mb = re.search(r"top\s*\[([^\]]*)\]", out)
        if mb:
            top = [int(x) for x in re.split(r"[,\s]+", mb.group(1).strip()) if x]
    return (int(m.group(1)) if m else None), top


def phase_reference():
    """Standalone tool check: sx-first-token vs the HuggingFace reference.

    Runs the same pipeline the engine runs (tokenize -> sx-embed -> sx-npu-all
    -> sx-first-token) once, keeps the layer-27 hidden, copies it to
    `host-as` and asks tools/first-token.py (torch) for the reference
    top-5. This is a test-only use of `host-as`; the request path itself
    stays on `host-b`.
    """
    hidden = "/tmp/sx-selftest-hidden.bin"
    remote_hidden = "/tmp/sx-selftest-layer27.bin"
    for path in local_leftovers():
        if path.startswith("/tmp/layer"):
            os.unlink(path)
    try:
        ids = _tok(MODEL, "Hello, my name is")
        check("tokenizer matches HF ids for short prompt",
              ids == [9707, 11, 847, 829, 374], ids)
        if ids is None:
            return
        p = _run([os.path.join(REPO, "sx-embed"), MODEL, hidden] + [str(i) for i in ids])
        hid_ok = (p.returncode == 0 and os.path.exists(hidden)
                  and os.path.getsize(hidden) == 512 * 2048 * 4)
        check("sx-embed writes 512x2048 for short prompt", hid_ok,
              (p.returncode, p.stderr.strip()[:120]))
        if p.returncode != 0:
            return
        env = dict(os.environ)
        libs = "/opt/xilinx/xrt/lib:/opt/rocm/lib"
        env["LD_LIBRARY_PATH"] = libs + (":" + env["LD_LIBRARY_PATH"]
                                         if env.get("LD_LIBRARY_PATH") else "")
        subprocess.run(["rm", "-rf", "/tmp/sx-selftest-kv"], capture_output=True)
        os.makedirs("/tmp/sx-selftest-kv", exist_ok=True)
        env.update({"SX_ALL": "1", "SX_PACK_CACHE": CACHE,
                    "SX_KV_DIR": "/tmp/sx-selftest-kv"})
        p = _run([os.path.join(REPO, "sx-npu-all"), MODEL, XCLBIN, INSTS, "0", hidden],
                 env=env)
        ok = p.returncode == 0 and os.path.getsize(LAYER27) == 512 * 2048 * 4
        check("sx-npu-all produces layer27 hidden", ok,
              (p.returncode, p.stderr.strip()[-200:]))
        if not ok:
            return
        p = _run([os.path.join(REPO, "sx-first-token"), MODEL, LAYER27, "4",
                  "--topk", "5"])
        ours_first, ours_top = _parse_first(p.stdout) if p.returncode == 0 else (None, None)
        check("sx-first-token first token 444", ours_first == 444,
              (p.returncode, p.stdout.strip()[:200], p.stderr.strip()[:200]))
        print("[sx-first-token]", p.stdout.strip(), flush=True)

        scp = subprocess.run(["scp", "-q"] + SSH_OPTS + [LAYER27,
                                                         f"{A_HOST}:{remote_hidden}"],
                             capture_output=True, text=True, timeout=120)
        ref_first = ref_top = None
        if scp.returncode == 0:
            r = ssh(f"{A_PY} {A_REPO}/tools/first-token.py {A_HF_DIR} "
                    f"{remote_hidden} 4", timeout=300)
            if r.returncode == 0:
                ref_first, ref_top = _parse_first(r.stdout)
            print("[python reference]", r.stdout.strip()[:300],
                  ("stderr=" + r.stderr.strip()[-200:]) if r.returncode else "", flush=True)
        check("python reference top5 available", ref_top is not None,
              (scp.returncode, ref_first, ref_top))
        # Rank 2/3 can swap: the int8 lm_head in the .sx and the fp16 HF
        # lm_head disagree by more than the fp16 logit gap of those two
        # candidates (measured: ref gap 0.031 = 2 fp16 ulp, int8 shifts the
        # two logits by +0.033/-0.039). The reference ordering is therefore
        # not reproducible from quantised weights; membership is.
        check("sx-first-token top5 set matches python reference",
              ours_top is not None and ref_top is not None
              and sorted(ours_top) == sorted(ref_top),
              f"ours={ours_top} ref={ref_top}")
        check("sx-first-token top3 set matches python reference",
              ours_top is not None and ref_top is not None
              and set(ours_top[:3]) == set(ref_top[:3]),
              f"ours={ours_top[:3]} ref={ref_top[:3]}")
        ref_first_ok = ref_first == ours_first
        check("sx-first-token first token matches python reference",
              ref_first_ok, f"ours={ours_first} ref={ref_first}")
    finally:
        try:
            os.unlink(hidden)
        except OSError:
            pass
        for path in glob.glob("/tmp/layer*_out.bin"):
            try:
                os.unlink(path)
            except OSError:
                pass
        subprocess.run(["ssh", "-n"] + SSH_OPTS +
                       [A_HOST, "--", f"rm -f {remote_hidden}"],
                       capture_output=True, text=True, timeout=60)
        subprocess.run(["rm", "-rf", "/tmp/sx-selftest-kv"], capture_output=True)


def phase_one(args):
    eng = Engine()

    eng.send({"op": "ping"})
    ping = []
    with eng.cv:
        end = time.time() + 60
        while time.time() < end:
            ping = [e for e in eng.events if e.get("op") == "ping"]
            if ping:
                break
            eng.cv.wait(0.2)
    check("ping", bool(ping) and ping[-1].get("status") == "ok",
          ping[-1] if ping else None)

    # input validation, no compute involved
    eng.send({"op": "submit", "id": "nohidden"})
    eng.send({"op": "submit", "id": "badpath", "hidden": "/tmp/does-not-exist.bin"})
    eng.send({"op": "submit", "id": "wrongsize", "hidden": "/etc/hostname"})
    eng.send({"op": "submit", "id": "wide", "prompt": "hi", "n": 99999})
    eng.send({"op": "bogus"})
    eng.p.stdin.write("{not json}\n")
    eng.p.stdin.flush()
    for rid, want in (("nohidden", "submit"), ("badpath", "verify"),
                      ("wrongsize", "verify"), ("wide", "submit")):
        r = eng.wait(rid, 20)
        check(f"reject {rid} at {want}",
              r is not None and r["status"] == "error" and r["stage"] == want, r)
    check("bad json -> parse error", len(eng.wait_errors("parse")) == 1,
          eng.errors("parse"))
    check("unknown op -> op error", len(eng.wait_errors("op")) == 1, eng.errors("op"))

    # happy path
    eng.send({"id": "a1", "prompt": "Hello, my name is", "n": 3})
    r = eng.wait("a1", 600)
    ok = r is not None and r["status"] == "ok"
    check("text prompt ok", ok, r)
    if ok:
        SINGLE["e2e"] = r["e2e_s"]
        check("first token 444", r["first"] == 444, r["first"])
        check("tokens 64721 11 323", r["tokens"] == [64721, 11, 323], r["tokens"])
        st = r.get("stages", {})
        check("stage breakdown present",
              all(k in st for k in ("embed_s", "npu_s", "state_build_s",
                                    "first_token_s", "decode_total_s")), sorted(st))
        check("no cross-machine stages in response",
              not any(k in st for k in ("upload_s", "fetch_s", "state_fetch_s",
                                        "state_upload_s"))
              and "scp" not in json.dumps(st), sorted(st))
        print("[a1 stages]", json.dumps(st), flush=True)

    m1 = eng.metrics()
    check("metrics snapshot", m1 is not None and m1.get("op") == "metrics")
    if m1:
        print("[metrics after a1]", json.dumps(m1), flush=True)
        check("metrics ok count", m1["requests"]["ok"] >= 1, m1["requests"])
        check("prefill util in (0,1]",
              0 < m1["workers"]["prefill"]["util"] <= 1.0, m1["workers"]["prefill"])
        check("nothing in flight after a1", m1["requests"]["in_flight"] == 0,
              m1["requests"])
        stage_names = set(m1["stage_s"])
        check("metrics stage table has only local stages",
              stage_names <= {"embed", "npu", "state_build", "first_token", "decode"},
              sorted(stage_names))

    if args.fast:
        return eng

    # duplicate id while the first is still queued, then drop it
    eng.send({"id": "dup", "prompt": "Hello, my name is", "n": 1})
    eng.send({"id": "dup", "prompt": "Hello, my name is", "n": 1})
    time.sleep(0.5)
    dups = [t for t in eng.errors("submit") if "duplicate" in (t.get("error") or "")]
    check("duplicate id rejected", len(dups) == 1, dups)
    eng.send({"op": "cancel", "id": "dup"})
    rd = eng.wait_terminal("dup", "cancelled", 60)
    check("duplicate-then-cancel closes out", rd is not None, rd)

    # cancel while queued behind a live request: wait for b1 to actually be
    # inside the npu stage before queueing b2, so b2 is unambiguously queued
    eng.send({"id": "b1", "prompt": "Hello, my name is", "n": 2})
    ev_b1 = eng.wait_event("b1", "npu_start", 180)
    check("b1 reached npu stage", ev_b1 is not None, ev_b1)
    eng.send({"id": "b2", "prompt": "Hello, my name is", "n": 2})
    time.sleep(0.2)
    t_cancel = time.time()
    eng.send({"op": "cancel", "id": "b2"})
    r2 = eng.wait("b2", 30)
    check("queued cancel is terminal and fast",
          r2 is not None and r2["status"] == "cancelled"
          and r2.get("stage") == "queued"
          and time.time() - t_cancel < 5, r2)
    r1 = eng.wait("b1", 600)
    check("live request unaffected by queued cancel",
          r1 is not None and r1["status"] == "ok", r1)

    # cancel mid-prefill: cooperative, aborts at the next stage boundary
    eng.send({"id": "c1", "prompt": "Hello, my name is", "n": 2})
    ev = eng.wait_event("c1", "npu_start", 180)
    check("c1 reached npu stage", ev is not None, ev)
    t_mid = time.time()
    eng.send({"op": "cancel", "id": "c1"})
    time.sleep(0.5)
    acks = [e for e in eng.events
            if e.get("id") == "c1" and e.get("event") == "cancel_ack"]
    check("mid-prefill cancel acked", bool(acks), acks)
    r3 = eng.wait_terminal("c1", "cancelled", 400)
    check("mid-prefill cancel -> cancelled", r3 is not None, r3)
    took = time.time() - t_mid
    # The NPU call must not be killed: the request is only closed at the next
    # stage boundary (stage == "state"), i.e. after the npu stage ran to
    # completion. Compare against c1's own npu span rather than a constant
    # calibrated to the old ~20 s NPU time, so the check stays about
    # cooperative semantics instead of wall-clock duration.
    try:
        t_npu0 = next(e["t_s"] for e in eng.events
                      if e.get("id") == "c1" and e.get("stage") == "npu_start")
        t_npu1 = next(e["t_s"] for e in eng.events
                      if e.get("id") == "c1" and e.get("stage") == "npu_done")
        c1_npu_s = t_npu1 - t_npu0
    except StopIteration:
        c1_npu_s = None
    check("cancel is cooperative: npu runs to completion",
          r3 is not None and r3.get("stage") == "state"
          and c1_npu_s is not None and took > 0.8 * c1_npu_s,
          f"{took:.1f}s after cancel, c1 npu={c1_npu_s}s")

    # two concurrent requests: decode of N overlaps prefill of N+1
    t_par = time.time()
    eng.send({"id": "d1", "prompt": "Hello, my name is", "n": 4})
    eng.send({"id": "d2", "prompt": "Hello, my name is", "n": 4})
    rd1 = eng.wait("d1", 900)
    rd2 = eng.wait("d2", 900)
    wall = time.time() - t_par
    ok_par = bool(rd1 and rd1["status"] == "ok" and rd2 and rd2["status"] == "ok")
    check("two concurrent requests ok", ok_par,
          (rd1 and rd1["status"], rd2 and rd2["status"]))
    if ok_par:
        sp1, sp2 = rd1.get("span", {}), rd2.get("span", {})
        # d1's decode window [prefill_end, end] must intersect d2's prefill window
        overlapped = (sp1.get("prefill_end") and sp2.get("start")
                      and sp1["prefill_end"] < sp2.get("prefill_end", 0)
                      and sp2["start"] < sp1["end"])
        check("decode of N overlaps prefill of N+1", bool(overlapped),
              f"d1 prefill_end={sp1.get('prefill_end')} end={sp1.get('end')} "
              f"d2 start={sp2.get('start')} prefill_end={sp2.get('prefill_end')}")
        print(f"[concurrency] wall={wall:.1f}s for 2 -> {wall / 2:.1f}s/req; "
              f"single-request e2e={SINGLE['e2e']}s; overlap saves "
              f"{(SINGLE['e2e'] or 0) - wall / 2:.1f}s/req "
              f"(upper bound is one decode of {rd1['decode_s']:.1f}s)", flush=True)

    m2 = eng.metrics()
    if m2:
        print("[metrics final]", json.dumps(m2), flush=True)
        c = m2["requests"]
        check("accounting closes",
              c["submitted"] >= c["ok"] + c["error"] + c["cancelled"] + c["busy"], c)
        check("cleanup errors zero", m2["cleanup"]["errors"] == 0, m2["cleanup"])
        check("cleanup removed files", m2["cleanup"]["files"] > 0, m2["cleanup"])
        check("stage averages exist", bool(m2["stage_avg_ms"]), m2["stage_avg_ms"])
    return eng


def phase_two_fault():
    """Fault injection: NPU backend path is broken on purpose."""
    eng = Engine({"SX_INSTS": "/tmp/definitely-missing-insts.bin"})
    eng.send({"op": "submit", "id": "f1", "prompt": "Hello, my name is", "n": 1})
    r = eng.wait("f1", 300)
    check("broken npu surfaces as error", r is not None and r["status"] == "error",
          r)
    check("error carries stage and rc", bool(r) and r.get("stage") == "npu"
          and "rc" in r, r)
    eng.send({"op": "ping"})
    time.sleep(0.4)
    check("engine survives fault", any(e.get("op") == "ping" for e in eng.events))
    m = eng.metrics()
    check("fault counted as error", bool(m) and m["requests"]["error"] >= 1,
          m and m["requests"])
    return eng


def phase_three_signal():
    """SIGTERM with a request in flight: drain, answer, then exit."""
    eng = Engine()
    eng.send({"id": "s1", "prompt": "Hello, my name is", "n": 2})
    ev = eng.wait_event("s1", "npu_start", 180)
    check("signal: request in flight at npu", ev is not None, ev)
    t0 = time.time()
    eng.p.terminate()
    try:
        rc = eng.p.wait(timeout=300)
    except subprocess.TimeoutExpired:
        eng.p.kill()
        rc = -9
    check("SIGTERM drains instead of aborting", rc == 0, rc)
    r = eng.wait("s1", 5)
    check("in-flight request still got a terminal",
          r is not None and r["status"] == "ok", r)
    check("drain finished within one prefill", time.time() - t0 < 120,
          f"{time.time() - t0:.1f}s")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    open(LOGF, "w").close()

    pre_local = local_leftovers()
    pre_agent = agent_leftovers()
    print(f"[pre] leftovers host-b={len(pre_local)} host-as={len(pre_agent)}",
          flush=True)

    t_start = time.time()
    if not args.fast:
        phase_reference()
        print(f"[ref] tool cross-check done after {time.time() - t_start:.1f}s",
              flush=True)
    eng = phase_one(args)
    rc = eng.shutdown()
    check("engine exits clean", rc == 0, rc)

    if not args.fast:
        feng = phase_two_fault()
        rc2 = feng.shutdown()
        check("fault engine exits clean", rc2 == 0, rc2)
        phase_three_signal()

    post_local = local_leftovers()
    post_agent = agent_leftovers()
    check("no temp left on host-b", not post_local, post_local)
    check("no temp left on host-as", not post_agent, post_agent)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== {passed}/{len(results)} checks passed in {time.time() - t_start:.1f}s ===",
          flush=True)
    with open(LOGF) as f:
        tail = f.readlines()[-20:]
    print("[stderr tail]", flush=True)
    for line in tail:
        print("  " + line.rstrip(), flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
