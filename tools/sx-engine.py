#!/usr/bin/env python3
"""PD-separated hybrid engine, fully local to the Strix Halo host.

stdin, one JSON object per line:
  {"id":"r1","prompt":"...","n":16}                   submit a text prompt
  {"id":"r1","hidden":"/abs/path","n":16,
   "first_row":-1,"pos0":512}                          submit a precomputed hidden
  {"op":"metrics"}                                     scheduler snapshot
  {"op":"cancel","id":"r1"} / {"op":"cancel","id":"all"} cooperative cancel
  {"op":"ping"}                                        readiness probe
  {"op":"shutdown"}                                    drain and exit

stdout, one JSON object per line: a line is TERMINAL for a request when its
"status" is ok|error|busy|cancelled. Lines carrying "event" are progress or
acknowledgements and must not be treated as terminal.

Stages: embed -> npu -> state_build -> first_token -> (decode) decode

Everything runs on `host-b` (the Strix Halo host) from the same .sx file:
  embed        tools/sx-tokenizer.py + ./sx-embed   (row gather, int8 dequant)
  npu          ./sx-npu-all                         (28-layer NPU prefill)
  state_build  tools/skv-to-state.py                (SKV1 -> llama state blob)
  first_token  ./sx-first-token                     (RMSNorm + int8 lm_head GEMV)
  decode       ./state-decode (or the resident ./state-decode-server)
                                                     GPU greedy decode

There is no ssh, no scp and no second machine in the request path; the
per-request scratch is local to `host-b`.

The two workers run concurrently, so a prefill for request N+1 overlaps the
decode of request N. Each request owns its KV/state paths and removes them on
every exit path (ok, error, cancelled).
"""
import fcntl
import glob
import importlib.util
import json
import math
import os
import queue
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

# ----------------------------------------------------------------- config
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SX_REPO") or os.path.dirname(HERE)
MODEL = os.environ.get("SX_MODEL", "/home/user/models/Qwen3-1.7B-gptq-xpu.sx")
# The shipped NPU prefill kernel: limb-stacked M=1536, 8 columns (A+B). The
# binaries live next to the recipe in bench/npu/xclbin/ so a fresh checkout runs
# without /tmp state; SX_XCLBIN/SX_INSTS still override them.
XCLBIN = os.environ.get("SX_XCLBIN", os.path.join(
    REPO, "bench/npu/xclbin/artifacts/wa1536_K512_N512_t64_4r.xclbin"))
INSTS = os.environ.get("SX_INSTS", os.path.join(
    REPO, "bench/npu/xclbin/artifacts/wa1536_K512_N512_t64_4r.bin"))
CACHE = os.environ.get("SX_PACK_CACHE", "/tmp/sx_pack_old")
GGUF = os.environ.get("SX_GGUF", "/home/user/models/Qwen3-1.7B-f16.gguf")
DECODE_BIN = os.environ.get("SX_DECODE_BIN", "/tmp/state-decode")
# decode execution: "server" = one resident state-decode-server per engine
# (model mmapped once, context created once); "proc" = legacy one process per
# request (`/tmp/state-decode`). Both paths must emit identical tokens.
DECODE_MODE = os.environ.get("SX_DECODE_MODE", "server")
DECODE_SERVER_BIN = os.environ.get("SX_DECODE_SERVER_BIN", "/tmp/state-decode-server")
MAX_QUEUE = int(os.environ.get("SX_MAX_QUEUE", "8"))
LOCK_PATH = os.environ.get("SX_LOCK", "/tmp/sx-engine.lock")

NPU_BIN = os.environ.get("SX_NPU_BIN", os.path.join(REPO, "sx-npu-all"))
EMBED_BIN = os.environ.get("SX_EMBED_BIN", os.path.join(REPO, "sx-embed"))
FIRST_BIN = os.environ.get("SX_FIRST_BIN", os.path.join(REPO, "sx-first-token"))
SKV2STATE = os.environ.get("SX_SKV2STATE", os.path.join(REPO, "tools", "skv-to-state.py"))
TOKENIZER_PY = os.environ.get("SX_TOKENIZER",
                             os.path.join(REPO, "tools", "sx-tokenizer.py"))
XRT_LIB = os.environ.get("SX_XRT_LIB", "/opt/xilinx/xrt/lib")
ROCM_LIB = os.environ.get("SX_ROCM_LIB", "/opt/rocm/lib")

SEQ = 512                                    # prefill window, tokens
HIDDEN = 2048                                # hidden width
N_LAYERS = 28
KV_EMBD = 1024                               # 8 kv heads * 128
HIDDEN_BYTES = SEQ * HIDDEN * 4              # one prefill hidden, 4 MiB
STATE_HDR = 704                              # magic/seq/cell hdr + 56*(type,row_size)
STATE_PER_TOK = N_LAYERS * 2 * KV_EMBD * 4 + 12   # 229388 B per cached token
LAYER27 = "/tmp/layer27_out.bin"             # fixed name written by sx-npu-all
LAYER_GLOB = "/tmp/layer*_out.bin"
STAGE_RE = re.compile(r"^/tmp/engine_[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")


def _t(name, default):
    return float(os.environ.get("SX_T_" + name) or default)


T_EMBED = _t("EMBED", 120)
T_NPU = _t("NPU", 900)
T_STATE = _t("STATE", 300)
T_FIRST = _t("FIRST", 120)
T_DECODE = _t("DECODE", 1800)
T_DECODE_START = _t("DECODE_START", 180)
TMP_TTL = float(os.environ.get("SX_TMP_TTL") or 1800)
WINDOW_S = float(os.environ.get("SX_WINDOW_S") or 60)
PROGRESS = os.environ.get("SX_PROGRESS", "0") == "1"

# ---------------------------------------------------------------- output
_out_lock = threading.Lock()


def emit(obj):
    line = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    with _out_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def note(text):
    """Human-readable trace goes to stderr so stdout stays machine-parseable."""
    with _out_lock:
        sys.stderr.write(text + "\n")
        sys.stderr.flush()


# ---------------------------------------------------------------- errors
class StageError(Exception):
    def __init__(self, stage, detail, rc=None, t_s=None):
        self.stage = stage
        self.detail = str(detail)[:600]
        self.rc = rc
        self.t_s = t_s
        super().__init__(f"{stage}: {self.detail}")


class Cancelled(Exception):
    def __init__(self, stage):
        self.stage = stage
        super().__init__("cancelled at " + stage)


def _env_with(**extra):
    env = dict(os.environ)
    libs = extra.pop("libs", None)
    if libs:
        old = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = libs + (":" + old if old else "")
    env.update(extra)
    return env


def run(argv, stage, timeout_s, stdin_text=None, env=None):
    """Run argv (list form, no shell) and raise StageError on rc!=0/timeout."""
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, capture_output=True, text=True,
                           timeout=timeout_s, check=False,
                           input=stdin_text, env=env,
                           stdin=subprocess.DEVNULL if stdin_text is None else None)
    except subprocess.TimeoutExpired:
        raise StageError(stage, f"timeout after {timeout_s:.0f}s", None,
                         time.monotonic() - t0)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        detail = (p.stderr or "").strip() or (p.stdout or "").strip()
        raise StageError(stage, detail[-600:] or "no output", p.returncode, dt)
    return p.stdout, dt


# --------------------------------------------------------------- metrics
class Hist:
    __slots__ = ("vals",)

    def __init__(self):
        self.vals = deque(maxlen=512)

    def add(self, x):
        self.vals.append(float(x))

    def summary(self):
        v = sorted(self.vals)
        n = len(v)
        if not n:
            return {"n": 0}

        def pct(p):
            i = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
            return round(v[i], 3)

        return {"n": n, "avg": round(sum(v) / n, 3), "p50": pct(0.50),
                "p95": pct(0.95), "max": round(v[-1], 3)}


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.counts = {k: 0 for k in ("submitted", "ok", "error", "busy",
                                      "cancelled", "rejected", "unknown_op")}
        self.stage_s = {}
        self.stage_n = {}
        self.lat = {k: Hist() for k in ("queue_wait_s", "prefill_s",
                                        "decode_s", "e2e_s")}
        self.busy = {"prefill": 0.0, "decode": 0.0}
        self.tokens_ok = 0
        self.window = deque()
        self.clean = {"files": 0, "bytes": 0, "errors": 0, "refused": 0}
        self.depth_max = {"prefill": 0, "decode": 0}
        self.queues = {}

    def inc(self, name, n=1):
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + n

    def stage(self, name, dt):
        with self.lock:
            self.stage_s[name] = self.stage_s.get(name, 0.0) + dt
            self.stage_n[name] = self.stage_n.get(name, 0) + 1

    def busy_add(self, worker, dt):
        with self.lock:
            self.busy[worker] += dt

    def observe_depth(self, name, depth):
        with self.lock:
            if depth > self.depth_max.get(name, 0):
                self.depth_max[name] = depth

    def cleaned(self, nfiles, nbytes, errors=0, refused=0):
        with self.lock:
            self.clean["files"] += nfiles
            self.clean["bytes"] += nbytes
            self.clean["errors"] += errors
            self.clean["refused"] += refused

    def _ok_tokens(self, tokens):
        now = time.monotonic()
        with self.lock:
            self.tokens_ok += tokens
            self.window.append((now, tokens))

    def record(self, status, edges, tokens=0):
        if status == "ok":
            self.inc("ok")
            self._ok_tokens(tokens)
        elif status == "cancelled":
            self.inc("cancelled")
        elif status == "busy":
            self.inc("busy")
        else:
            self.inc("error")
        with self.lock:
            for name, val in edges.items():
                if val is not None:
                    self.lat[name].add(val)

    def snapshot(self, reg):
        now = time.monotonic()
        with self.lock:
            while self.window and self.window[0][0] < now - WINDOW_S:
                self.window.popleft()
            win_tok = sum(t for _, t in self.window)
            win_n = len(self.window)
            span = min(WINDOW_S, max(now - self.t0, 1e-6))
            up = now - self.t0
            inflight = reg.stage_counts()
            return {
                "op": "metrics",
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "uptime_s": round(up, 2),
                "queues": {name: {"depth": q.qsize(), "max": MAX_QUEUE,
                                  "depth_max": self.depth_max.get(name, 0)}
                           for name, q in self.queues.items()},
                "workers": {
                    "prefill": {"busy_s": round(self.busy["prefill"], 2),
                                "util": round(self.busy["prefill"] / up, 3) if up else 0.0,
                                "in_flight": inflight.get("prefill", 0)},
                    "decode": {"busy_s": round(self.busy["decode"], 2),
                               "util": round(self.busy["decode"] / up, 3) if up else 0.0,
                               "in_flight": inflight.get("decode", 0)},
                },
                "requests": dict(self.counts, in_flight=sum(inflight.values()),
                                 queued=inflight.get("queued", 0)),
                "latency_s": {k: v.summary() for k, v in self.lat.items()},
                "stage_s": {k: round(v, 3) for k, v in sorted(self.stage_s.items())},
                "stage_avg_ms": {k: round(1000.0 * v / max(self.stage_n[k], 1), 1)
                                 for k, v in sorted(self.stage_s.items())},
                "goodput": {
                    "tokens_ok": self.tokens_ok,
                    "window_s": WINDOW_S,
                    "tok_s_window": round(win_tok / span, 3),
                    "tok_s_cumulative": round(self.tokens_ok / max(up, 1e-6), 3),
                    "req_s_window": round(win_n / span, 4),
                },
                "cleanup": dict(self.clean,
                                tmp_left_local=len(glob.glob("/tmp/engine_*")),
                                tmp_left_layer=len(glob.glob(LAYER_GLOB))),
                "decode_path": {
                    "mode": DECODE_MODE,
                    "server_pid": (_DECODE_SERVER.p.pid
                                   if (_DECODE_SERVER is not None and _DECODE_SERVER.alive())
                                   else None),
                    "server_requests": (_DECODE_SERVER.requests
                                        if _DECODE_SERVER is not None else 0),
                },
            }


M = Metrics()


# ------------------------------------------------------------- registry
class Req:
    def __init__(self, rid, n, prompt=None, hidden=None, first_row=-1, pos0=SEQ):
        self.rid = rid
        self.n = n
        self.prompt = prompt
        self.hidden = hidden
        self.first_row = first_row
        self.pos0 = pos0
        self.first = None
        self.t_submit = time.monotonic()
        self.t_start = None
        self.t_prefill = None
        self.t_decode_start = None
        self.stage = "queued"
        self.cancel = False
        self.done = False
        self.lock = threading.Lock()
        self.tag = ""
        self.stages = {}
        self.paths = set()          # local files/dirs this engine created
        self.first_top = None
        self.npu_ran = False
        self.stream = False

    def check(self, stage):
        if self.cancel:
            raise Cancelled(stage)

    def take(self, name):
        self.stage = name


class Registry:
    def __init__(self):
        self.lock = threading.Lock()
        self.reqs = {}

    def add(self, req):
        with self.lock:
            if req.rid in self.reqs:
                return False
            self.reqs[req.rid] = req
            return True

    def get(self, rid):
        with self.lock:
            return self.reqs.get(rid)

    def pop(self, rid):
        with self.lock:
            return self.reqs.pop(rid, None)

    def all(self):
        with self.lock:
            return list(self.reqs.values())

    def stage_counts(self):
        out = {}
        with self.lock:
            for r in self.reqs.values():
                out[r.stage] = out.get(r.stage, 0) + 1
        return out


REG = Registry()
prefill_q = queue.Queue(maxsize=MAX_QUEUE)
decode_q = queue.Queue(maxsize=MAX_QUEUE)
M.queues = {"prefill": prefill_q, "decode": decode_q}

TOK = None  # tokenizer instance, loaded in main()


# -------------------------------------------------------------- cleanup
def _rm_local(path):
    if not STAGE_RE.match(path):
        M.cleaned(0, 0, refused=1)
        return
    if os.path.isdir(path):
        try:
            size = sum(os.path.getsize(os.path.join(d, f))
                       for d, _, fs in os.walk(path) for f in fs)
        except OSError:
            size = 0
        try:
            shutil.rmtree(path)
            M.cleaned(1, size)
        except FileNotFoundError:
            pass
        except OSError:
            M.cleaned(0, 0, errors=1)
        return
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    try:
        os.unlink(path)
        M.cleaned(1, size)
    except FileNotFoundError:
        pass
    except OSError:
        M.cleaned(0, 0, errors=1)


def _rm_layer_outputs():
    """Remove the fixed-name layer outputs written by sx-npu-all."""
    for path in glob.glob(LAYER_GLOB):
        try:
            os.unlink(path)
        except OSError:
            pass


def cleanup_req(req):
    # Per-request files only. /tmp/layer*_out.bin are fixed names shared by the
    # single prefill worker, so they are removed by that worker (prefill end or
    # error), never by a queued request that never ran the NPU.
    if req.paths:
        for p in sorted(req.paths):
            _rm_local(p)
        req.paths.clear()


def sweep(ttl_s=None, why="startup"):
    """Remove stale per-request scratch. Only engine-owned /tmp names are touched."""
    n = 0
    for pattern in ("/tmp/engine_*", LAYER_GLOB):
        for p in glob.glob(pattern):
            try:
                if ttl_s is not None and time.time() - os.path.getmtime(p) < ttl_s:
                    continue
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    os.unlink(p)
                n += 1
            except OSError:
                pass
    note(f"[sweep] {why}: removed {n} stale local entries (ttl={ttl_s})")


# --------------------------------------------------------------- helpers
def finish(req, payload):
    """Emit exactly one terminal line per request."""
    with req.lock:
        if req.done:
            return False
        req.done = True
    REG.pop(req.rid)
    emit(payload)
    return True


def fail(req, stage, exc, e2e=None):
    payload = {"id": req.rid, "status": "error", "stage": stage,
               "error": getattr(exc, "detail", str(exc))}
    if getattr(exc, "rc", None) is not None:
        payload["rc"] = exc.rc
    if e2e is not None:
        payload["e2e_s"] = round(e2e, 3)
    cleanup_req(req)
    M.record("error", {"e2e_s": e2e})
    finish(req, payload)


def _cancel_terminal(req, stage):
    e2e = time.monotonic() - req.t_start if req.t_start else \
        time.monotonic() - req.t_submit
    cleanup_req(req)
    M.record("cancelled", {"e2e_s": e2e})
    finish(req, {"id": req.rid, "status": "cancelled", "stage": stage,
                 "e2e_s": round(e2e, 3)})


def _check_hidden(path):
    if not path or not os.path.isabs(path):
        raise StageError("verify", "hidden path must be absolute")
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise StageError("verify", f"hidden unreadable: {e.strerror} ({path})")
    if size != HIDDEN_BYTES:
        raise StageError("verify", f"hidden size {size} != {HIDDEN_BYTES}")


def _check_layer(path, t_run):
    try:
        size = os.path.getsize(path)
        mtime = os.path.getmtime(path)
    except OSError as e:
        raise StageError("verify", f"layer27 missing: {e.strerror} ({path})")
    if size != HIDDEN_BYTES:
        raise StageError("verify", f"layer27 size {size} != {HIDDEN_BYTES}")
    if mtime < int(t_run) - 2:
        raise StageError("verify", "layer27 is stale (mtime older than this run)")


def _check_state(path, tokens):
    want = STATE_HDR + STATE_PER_TOK * tokens
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise StageError("verify", f"state missing: {e.strerror} ({path})")
    if size != want:
        raise StageError("verify", f"state size {size} != {want} for {tokens} tokens")


def _progress(req, stage):
    if PROGRESS:
        emit({"id": req.rid, "event": "stage", "stage": stage,
              "t_s": round(time.monotonic() - req.t_submit, 3)})


# ---------------------------------------------------------- decode server
class DecodeServer:
    """Resident state-decode process (model loaded once, context built once).

    Protocol: JSON lines on stdin/stdout; see strix.cpp
    tools/state-decode-server.cpp. The engine spawns exactly one of these and
    supervises it: if it dies, the in-flight request gets a terminal error and
    the next request starts a fresh server.
    """
    def __init__(self, bin_path, gguf):
        self.bin = bin_path
        self.gguf = gguf
        self.p = None
        self.buf = b""
        self.requests = 0

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def start(self):
        env = _env_with(libs=ROCM_LIB)
        self.p = subprocess.Popen([self.bin, self.gguf],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  bufsize=0, env=env)
        self.buf = b""
        self.requests = 0
        resp = self.request({"op": "ping"}, T_DECODE_START)
        if resp.get("status") != "ok":
            raise StageError("decode", f"decode server ping failed: {resp}")
        note(f"[decode] server up pid={self.p.pid}")

    def request(self, obj, timeout_s):
        if not self.alive():
            raise StageError("decode", "decode server is not running")
        try:
            self.p.stdin.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise StageError("decode", f"decode server write failed: {e}")
        deadline = time.monotonic() + timeout_s
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise StageError("decode", f"decode server timeout after {timeout_s:.0f}s")
            try:
                ready, _, _ = select.select([self.p.stdout], [], [], left)
            except (OSError, ValueError) as e:
                raise StageError("decode", f"decode server wait failed: {e}")
            if not ready:
                raise StageError("decode", f"decode server timeout after {timeout_s:.0f}s")
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk:
                raise StageError("decode",
                                 f"decode server died mid-request (exit {self.p.poll()})")
            self.buf += chunk
        raw, self.buf = self.buf.split(b"\n", 1)
        try:
            resp = json.loads(raw.decode())
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise StageError("decode", f"decode server bad response: {e}")
        self.requests += 1
        return resp

    def request_stream(self, obj, timeout_s, on_event):
        """Like request(), but calls on_event(line) for every intermediate
        -- wait: only token event lines are delivered; the terminal dict is
        returned. Used for SSE streaming."""
        if not self.alive():
            raise StageError("decode", "decode server is not running")
        try:
            self.p.stdin.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise StageError("decode", f"decode server write failed: {e}")
        deadline = time.monotonic() + timeout_s
        while True:
            while b"\n" in self.buf:
                raw, self.buf = self.buf.split(b"\n", 1)
                if not raw.strip():
                    continue
                try:
                    resp = json.loads(raw.decode())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if resp.get("event") == "token":
                    on_event(resp)
                    continue
                if resp.get("status") in ("ok", "error"):
                    self.requests += 1
                    return resp
            left = deadline - time.monotonic()
            if left <= 0:
                raise StageError("decode", f"decode server timeout after {timeout_s:.0f}s")
            try:
                ready, _, _ = select.select([self.p.stdout], [], [], left)
            except (OSError, ValueError) as e:
                raise StageError("decode", f"decode server wait failed: {e}")
            if not ready:
                raise StageError("decode", f"decode server timeout after {timeout_s:.0f}s")
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk:
                raise StageError("decode",
                                 f"decode server died mid-request (exit {self.p.poll()})")
            self.buf += chunk

    def stop(self):
        p = self.p
        self.p = None
        self.buf = b""
        if p is None:
            return
        try:
            if p.poll() is None:
                p.stdin.write(b'{"op":"shutdown"}\n')
                p.stdin.flush()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            try:
                p.kill()
            except OSError:
                pass
        finally:
            for f in (p.stdin, p.stdout):
                try:
                    f.close()
                except (OSError, ValueError):
                    pass
        note(f"[decode] server stopped (requests={self.requests})")


_DECODE_SERVER = None


def _reap_decode_server():
    global _DECODE_SERVER
    srv = _DECODE_SERVER
    if srv is not None and not srv.alive():
        rc = srv.p.poll() if srv.p is not None else None
        srv.stop()
        _DECODE_SERVER = None
        note(f"[decode] server dead (exit {rc}); will restart on next request")


def _decode_server():
    global _DECODE_SERVER
    _reap_decode_server()
    if _DECODE_SERVER is not None:
        return _DECODE_SERVER
    srv = DecodeServer(DECODE_SERVER_BIN, GGUF)
    srv.start()
    _DECODE_SERVER = srv
    return srv


def _stop_decode_server():
    global _DECODE_SERVER
    if _DECODE_SERVER is not None:
        _DECODE_SERVER.stop()
        _DECODE_SERVER = None


# --------------------------------------------------------------- workers
def prefill_worker():
    while True:
        req = prefill_q.get()
        if req is None:
            prefill_q.task_done()
            return
        t_busy = time.monotonic()
        try:
            if req.cancel:
                raise Cancelled("queued")
            req.t_start = time.monotonic()
            req.take("prefill")
            tag = uuid.uuid4().hex[:8]
            req.tag = tag
            hidden_local = f"/tmp/engine_{tag}_hidden.bin"
            kv_local = f"/tmp/engine_{tag}_kv"
            state_local = f"/tmp/engine_{tag}_state.bin"
            req.paths.update({hidden_local, kv_local, state_local})

            # 1) tokenize + embed, local, from the .sx weights
            if req.prompt is not None:
                t_embed = time.monotonic()
                try:
                    ids = TOK.encode(req.prompt)
                except Exception as e:                       # noqa: BLE001
                    raise StageError("embed", f"tokenize failed: {e}")
                ids = ids[:SEQ]
                if not ids:
                    raise StageError("embed", "prompt produced no tokens")
                real_len = len(ids)
                run([EMBED_BIN, MODEL, hidden_local] + [str(i) for i in ids],
                    "embed", T_EMBED)
                dt = time.monotonic() - t_embed
                M.stage("embed", dt)
                req.stages["embed_s"] = round(dt, 3)
                req.stages["embed_tokens"] = real_len
                req.first_row = real_len - 1
                req.pos0 = real_len
                req.hidden = hidden_local
            else:
                hidden_local = req.hidden
            _check_hidden(hidden_local)
            _progress(req, "embedded")

            # 2) NPU prefill, local, 28 layers. The fixed remote scratch names
            #    mean only one prefill may run at a time; the flock enforces it.
            req.check("npu")
            _rm_layer_outputs()
            shutil.rmtree(kv_local, ignore_errors=True)
            os.makedirs(kv_local, exist_ok=True)
            npu_env = _env_with(libs=f"{XRT_LIB}:{ROCM_LIB}", SX_ALL="1",
                                SX_PACK_CACHE=CACHE, SX_KV_DIR=kv_local)
            _progress(req, "npu_start")
            _, dt = run([NPU_BIN, MODEL, XCLBIN, INSTS, "0", hidden_local],
                        "npu", T_NPU, env=npu_env)
            req.npu_ran = True
            M.stage("npu", dt)
            req.stages["npu_s"] = round(dt, 3)
            _progress(req, "npu_done")
            _check_layer(LAYER27, req.t_start)
            req.check("state")

            # 3) state build, local
            tokens = min(max(int(req.pos0), 1), SEQ)
            out, dt = run([sys.executable, SKV2STATE, kv_local, state_local,
                           str(tokens)], "state_build", T_STATE)
            M.stage("state_build", dt)
            req.stages["state_build_s"] = round(dt, 3)
            _check_state(state_local, tokens)
            req.check("first_token")

            # 4) final norm + lm_head, local, from the .sx weights
            out, dt = run([FIRST_BIN, MODEL, LAYER27, str(req.first_row)],
                          "first_token", T_FIRST)
            M.stage("first_token", dt)
            req.stages["first_token_s"] = round(dt, 3)
            mt = re.search(r"timing load_s=([\d.]+) compute_s=([\d.]+)", out)
            if mt:
                req.stages["first_token_load_s"] = float(mt.group(1))
                req.stages["first_token_compute_s"] = float(mt.group(2))
            m = re.search(r"first_token\s+(\d+)", out)
            if not m:
                raise StageError("first_token", "no first_token in output")
            req.first = int(m.group(1))
            mt = re.search(r"^top((?: \d+)+)$", out, re.M)
            if mt:
                req.first_top = [int(x) for x in mt.group(1).split()]
            _rm_layer_outputs()

            req.t_prefill = time.monotonic()
            req.stages["prefill_total_s"] = round(req.t_prefill - req.t_start, 3)
            M.observe_depth("decode", decode_q.qsize() + 1)
            req.take("queued")
            note(f"[prefill] done {req.rid} {req.stages['prefill_total_s']}s")
            decode_q.put(req)
        except Cancelled as e:
            note(f"[prefill] cancelled {req.rid} at {e.stage}")
            _cancel_terminal(req, e.stage)
        except StageError as e:
            note(f"[prefill] error {req.rid} {e.stage}: {e.detail}")
            e2e = time.monotonic() - req.t_start if req.t_start else None
            fail(req, e.stage, e, e2e)
        except Exception as e:                                   # noqa: BLE001
            note(f"[prefill] unexpected {req.rid}: {e!r}")
            fail(req, "prefill", e)
        finally:
            if req.npu_ran:
                _rm_layer_outputs()
            M.busy_add("prefill", time.monotonic() - t_busy)
            prefill_q.task_done()


def decode_worker():
    while True:
        req = decode_q.get()
        if req is None:
            decode_q.task_done()
            return
        t_busy = time.monotonic()
        done = False
        try:
            if req.cancel:
                raise Cancelled("queued")
            req.t_decode_start = time.monotonic()
            req.take("decode")
            state_local = f"/tmp/engine_{req.tag}_state.bin"
            req.check("decode")
            if DECODE_MODE == "server":
                srv = _decode_server()
                t_srv = time.monotonic()
                if req.stream:
                    def _on_token(ev):
                        emit({"id": req.rid, "event": "token",
                              "index": ev.get("index"), "token": ev.get("token")})
                    resp = srv.request_stream(
                        {"op": "decode", "id": req.rid, "state": state_local,
                         "first": int(req.first), "n": int(req.n),
                         "pos0": int(min(req.pos0, SEQ)), "stream": True},
                        T_DECODE, _on_token)
                else:
                    resp = srv.request({"op": "decode", "id": req.rid,
                                        "state": state_local, "first": int(req.first),
                                        "n": int(req.n),
                                        "pos0": int(min(req.pos0, SEQ))}, T_DECODE)
                dt = time.monotonic() - t_srv
                M.stage("decode", dt)
                if resp.get("status") != "ok":
                    raise StageError("decode", resp.get("error") or "decode server error")
                toks = [int(x) for x in resp.get("tokens", [])]
            else:
                dec_env = _env_with(libs=ROCM_LIB)
                out, dt = run([DECODE_BIN, GGUF, state_local, str(req.first),
                               str(req.n), str(int(min(req.pos0, SEQ)))],
                              "decode", T_DECODE, env=dec_env)
                M.stage("decode", dt)
                toks = [int(x.split()[1]) for x in out.strip().splitlines()
                        if x.strip() and x.split()[0].isdigit()
                        and len(x.split()) == 2]
            decode_s = time.monotonic() - req.t_decode_start
            now_mono = time.monotonic()
            e2e = now_mono - req.t_submit
            qwait = (req.t_start - req.t_submit) if req.t_start else None
            prefill_s = (req.t_prefill - req.t_start) if req.t_prefill else None
            ntok = 1 + len(toks)

            def ep(mono):
                return round(time.time() - (now_mono - mono), 3)

            payload = {
                "id": req.rid, "status": "ok",
                "first": req.first, "tokens": toks, "n_tokens": ntok,
                "n_requested": req.n,
                "first_top": req.first_top,
                # kept for existing callers
                "prefill_s": round(prefill_s, 3) if prefill_s is not None else None,
                "decode_s": round(decode_s, 3),
                "e2e_s": round(e2e, 3),
                "queue_wait_s": round(qwait, 3) if qwait is not None else None,
                "tok_s": round(ntok / e2e, 4) if e2e > 0 else None,
                "span": {"submit": ep(req.t_submit),
                         "start": ep(req.t_start) if req.t_start else None,
                         "prefill_end": ep(req.t_prefill) if req.t_prefill else None,
                         "end": ep(now_mono)},
                "stages": dict(req.stages, decode_total_s=round(decode_s, 3)),
            }
            if len(toks) < int(req.n):
                payload["tokens_short"] = True
            cleanup_req(req)
            M.record("ok", {"queue_wait_s": qwait, "prefill_s": prefill_s,
                            "decode_s": decode_s, "e2e_s": e2e}, tokens=ntok)
            finish(req, payload)
            done = True
            note(f"[decode] done {req.rid} {round(decode_s, 2)}s e2e {round(e2e, 2)}s")
        except Cancelled as e:
            note(f"[decode] cancelled {req.rid} at {e.stage}")
            _cancel_terminal(req, e.stage)
            done = True
        except StageError as e:
            note(f"[decode] error {req.rid} {e.stage}: {e.detail}")
            if DECODE_MODE == "server":
                _reap_decode_server()
            fail(req, e.stage, e)
            done = True
        except Exception as e:                                   # noqa: BLE001
            note(f"[decode] unexpected {req.rid}: {e!r}")
            if DECODE_MODE == "server":
                _reap_decode_server()
            fail(req, "decode", e)
            done = True
        finally:
            if not done:
                cleanup_req(req)
            M.busy_add("decode", time.monotonic() - t_busy)
            decode_q.task_done()


# ---------------------------------------------------------------- submit
RID_CLEAN = re.compile(r"[^A-Za-z0-9._-]")


def _submit(msg):
    rid = msg.get("id")
    rid = str(rid) if rid is not None else f"r{int(time.time() * 1000) % 10 ** 9}"
    M.inc("submitted")
    if not rid or len(rid) > 64 or RID_CLEAN.sub("", rid) != rid:
        M.inc("rejected")
        emit({"id": None, "status": "error", "stage": "submit",
              "error": "bad id (allowed: A-Z a-z 0-9 . _ -, max 64)"})
        return
    prompt = msg.get("prompt")
    hidden = msg.get("hidden")
    try:
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt:
                raise StageError("submit", "prompt must be a non-empty string")
            if len(prompt) > 16384:
                raise StageError("submit", "prompt longer than 16384 chars")
        elif hidden is not None:
            if not isinstance(hidden, str) or not os.path.isabs(hidden):
                raise StageError("submit", "hidden must be an absolute path")
            _check_hidden(hidden)
        else:
            raise StageError("submit", "need prompt or hidden")
        n = int(msg.get("n") or 16)
        if not 1 <= n <= 1024:
            raise StageError("submit", "n out of range 1..1024")
        pos0 = int(msg.get("pos0") or SEQ)
        if not 1 <= pos0 <= SEQ:
            raise StageError("submit", "pos0 out of range 1..512")
        first_row = int(msg.get("first_row", -1))
        if not -SEQ <= first_row < SEQ:
            raise StageError("submit", "first_row out of range")
        stream = msg.get("stream", False)
        if not isinstance(stream, bool):
            raise StageError("submit", "stream must be a boolean")
        req = Req(rid, n, prompt=prompt, hidden=hidden,
                  first_row=first_row, pos0=pos0)
        req.stream = stream
        if not REG.add(req):
            M.inc("rejected")
            emit({"id": rid, "status": "error", "stage": "submit",
                  "error": "duplicate id"})
            return
        M.observe_depth("prefill", prefill_q.qsize() + 1)
        prefill_q.put_nowait(req)
        if PROGRESS:
            emit({"id": rid, "event": "accepted",
                  "queue_depth": prefill_q.qsize()})
    except queue.Full:
        REG.pop(rid)
        M.inc("busy")
        emit({"id": rid, "status": "busy", "stage": "submit",
              "error": f"prefill queue full (max {MAX_QUEUE})"})
    except StageError as e:
        M.inc("rejected")
        emit({"id": rid, "status": "error", "stage": e.stage, "error": e.detail})
    except (TypeError, ValueError) as e:
        M.inc("rejected")
        emit({"id": rid, "status": "error", "stage": "submit",
              "error": f"bad field: {e}"})


def _drop_from_queue(q, req):
    """Remove an unstarted request from a queue without hanging join()."""
    with q.mutex:
        try:
            q.queue.remove(req)
        except ValueError:
            return False
        q.unfinished_tasks -= 1
        q.not_full.notify()
    return True


def _cancel(msg):
    rid = msg.get("id")
    if rid == "all":
        targets = REG.all()
    else:
        r = REG.get(str(rid))
        targets = [r] if r else []
        if not targets:
            emit({"id": rid, "status": "error", "stage": "cancel",
                  "error": "unknown id"})
            return
    for req in targets:
        req.cancel = True
        dropped = _drop_from_queue(prefill_q, req) or _drop_from_queue(decode_q, req)
        if dropped:
            note(f"[cancel] dropped queued {req.rid}")
            _cancel_terminal(req, "queued")
        else:
            emit({"id": req.rid, "event": "cancel_ack",
                  "stage": req.stage, "accepted": True})


# ------------------------------------------------------------------ main
def load_tokenizer():
    spec = importlib.util.spec_from_file_location("sx_tokenizer", TOKENIZER_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load tokenizer module: " + TOKENIZER_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Tokenizer(MODEL)


def main():
    global TOK
    lock_f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        emit({"id": None, "status": "error", "stage": "startup",
              "error": f"another engine instance holds {LOCK_PATH} "
                       f"(fixed /tmp/layer*_out.bin names collide); set SX_LOCK to override"})
        return 2

    try:
        TOK = load_tokenizer()
        note(f"[engine] tokenizer from {MODEL}: {len(TOK.vocab)} base tokens, "
             f"{len(TOK.added)} added")
    except Exception as e:                                       # noqa: BLE001
        emit({"id": None, "status": "error", "stage": "startup",
              "error": f"tokenizer load failed: {e}"})
        return 2

    sweep(TMP_TTL, "startup")
    # Resident decode server: started once, before the request loop, so the
    # model load is not charged to the first request's decode stage.
    if DECODE_MODE == "server":
        try:
            _decode_server()
        except Exception as e:                                       # noqa: BLE001
            emit({"id": None, "status": "error", "stage": "startup",
                  "error": f"decode server start failed: {getattr(e, 'detail', e)}"})
            return 2
    tp = threading.Thread(target=prefill_worker, name="prefill", daemon=True)
    td = threading.Thread(target=decode_worker, name="decode", daemon=True)
    tp.start()
    td.start()
    note("[engine] ready (local PD workers up)")

    stop = threading.Event()

    def _sig(signum, frame):
        stop.set()
        raise KeyboardInterrupt

    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, _sig)
        except ValueError:
            pass

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                M.inc("rejected")
                emit({"id": None, "status": "error", "stage": "parse",
                      "error": f"bad json: {e.msg} at col {e.colno}"})
                continue
            if not isinstance(msg, dict):
                M.inc("rejected")
                emit({"id": None, "status": "error", "stage": "parse",
                      "error": "line must be a json object"})
                continue
            op = msg.get("op")
            if op in (None, "submit"):
                _submit(msg)
            elif op == "metrics":
                emit(M.snapshot(REG))
            elif op == "cancel":
                _cancel(msg)
            elif op == "ping":
                emit({"op": "ping", "status": "ok",
                      "uptime_s": round(time.monotonic() - M.t0, 2),
                      "queue_depth": prefill_q.qsize(),
                      "in_flight": sum(REG.stage_counts().values())})
            elif op == "shutdown":
                break
            else:
                M.inc("unknown_op")
                emit({"id": msg.get("id"), "status": "error", "stage": "op",
                      "error": f"unknown op {op!r}"})
    except KeyboardInterrupt:
        note("[engine] signal, draining")

    # drain: refuse new work, cancel what has not started, let in-flight finish.
    # Sentinels go in stages: the prefill worker may still hand a request to the
    # decode worker, so decode_q must only be closed after prefill has stopped.
    for req in REG.all():
        if req.stage == "queued":
            req.cancel = True
            _drop_from_queue(prefill_q, req) or _drop_from_queue(decode_q, req)
            _cancel_terminal(req, "queued")
    prefill_q.put(None)
    tp.join(max(1.0, T_NPU + 60))
    decode_q.put(None)
    td.join(max(1.0, 300))
    if tp.is_alive() or td.is_alive():
        note("[engine] exit with workers still busy; startup sweep will collect")
    else:
        sweep(None, "shutdown")
    _stop_decode_server()
    emit({"op": "shutdown", "status": "ok", "uptime_s": round(time.monotonic() - M.t0, 2),
          "requests": dict(M.counts)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
