#!/usr/bin/env python3
"""HTTP service wrapper around tools/sx-engine.py (standard library only).

A thin layer: exactly one engine subprocess is driven over its JSON-lines
protocol (stdin/stdout). The engine remains the only place where tokens are
computed (greedy argmax, single sequence, fixed 512-token context); this file
adds HTTP, admission control, client-disconnect cancellation, timeouts,
OpenAI-shaped JSON and a request log.

Endpoints
  POST /v1/completions       {model?, prompt, max_tokens, temperature?, stop?}
  POST /v1/chat/completions  {model?, messages:[{role,content}], max_tokens,
                              temperature?, stop?}
  GET  /healthz              engine alive + queue depth + last request
  GET  /metrics              pass-through of the engine's metrics snapshot

`temperature` is greedy-only: absent or 0 is accepted, anything else returns
400 with error.message == "greedy only" (never silently ignored).

Accounting convention (one convention for all fields): a completion is the
engine's post-first tokens -- `sx.tokens` -- and the first generated token is
reported separately as `sx.first_token`. So
`choices[].text == decode(sx.tokens)` and
`usage.completion_tokens == len(sx.tokens)`, and `max_tokens` is the engine's
`n` (post-first token budget). The first token is never folded into the
completion text; that keeps the three fields consistent. This is documented in
the devlog.

Non-standard field `sx` = {tokens, first_token, prefill_s, decode_s}: `tokens`
are the engine's post-first tokens, for reconciliation with the engine logs.

The engine's own capability limits are unchanged and enforced by the engine:
greedy-only sampling, single sequence, fixed 512-token context (longer prompts
are truncated by the engine).
"""
import argparse
import fcntl
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_ENGINE = os.path.join(HERE, "sx-engine.py")
DEFAULT_MODEL = os.environ.get("SX_MODEL", "/home/user/models/Qwen3-1.7B-gptq-xpu.sx")
TERMINAL = ("ok", "error", "busy", "cancelled")
MAX_ENGINE_N = 1024          # engine rejects n outside 1..1024


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --------------------------------------------------------------------- log
class FileLog:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.f = open(path, "a", buffering=1, encoding="utf-8")

    def line(self, **fields):
        msg = " ".join(f"{k}={v}" for k, v in fields.items())
        with self.lock:
            self.f.write(f"{now_iso()} {msg}\n")
            self.f.flush()

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass


# ------------------------------------------------------------------ engine
class EngineUnavailable(Exception):
    pass


class EngineTimeout(Exception):
    pass


class ClientGone(Exception):
    pass


class Engine:
    """One sx-engine.py subprocess, JSON-lines request/response."""

    def __init__(self, argv, env, stderr):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=stderr,
                                  text=True, bufsize=1, env=env)
        self._cv = threading.Condition()
        self._terms = {}      # rid -> terminal dict (None while pending)
        self._events = {}     # rid -> [event dicts]
        self._ops = {}        # op name -> response dict
        self._op_lock = threading.Lock()
        self._eof = False
        threading.Thread(target=self._reader, name="engine-reader",
                         daemon=True).start()

    # -- io ---------------------------------------------------------------
    def _reader(self):
        try:
            for line in self.p.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rid = obj.get("id")
                with self._cv:
                    if rid is not None:
                        if obj.get("status") in TERMINAL:
                            self._terms[rid] = obj
                        else:
                            self._events.setdefault(rid, []).append(obj)
                        self._cv.notify_all()
                    elif obj.get("op") in ("ping", "metrics", "shutdown"):
                        self._ops[obj["op"]] = obj
                        self._cv.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self._cv:
                self._eof = True
                self._cv.notify_all()

    def _write(self, obj):
        if self.p.poll() is not None:
            raise EngineUnavailable(f"engine exited (rc={self.p.returncode})")
        try:
            self.p.stdin.write(json.dumps(obj, separators=(",", ":")) + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise EngineUnavailable(f"engine write failed: {e}")

    # -- requests ---------------------------------------------------------
    def alive(self):
        return self.p.poll() is None

    def submit(self, rid, prompt, n, stream=False):
        with self._cv:
            self._terms[rid] = None
        msg = {"id": rid, "prompt": prompt, "n": int(n)}
        if stream:
            msg["stream"] = True
        self._write(msg)

    def cancel(self, rid):
        try:
            self._write({"op": "cancel", "id": rid})
        except EngineUnavailable:
            pass

    def wait_terminal(self, rid, timeout_s, poll=None):
        deadline = time.monotonic() + timeout_s
        while True:
            with self._cv:
                term = self._terms.get(rid)
                if term is not None:
                    return term
                if self._eof:
                    raise EngineUnavailable("engine exited while request in flight")
                self._cv.wait(0.1)
            if poll is not None:
                poll()
            if time.monotonic() > deadline:
                raise EngineTimeout(f"request timed out after {timeout_s:.0f}s")

    def stream(self, rid, timeout_s, on_event, poll=None):
        """Consume engine `event: token` lines as they arrive; return terminal."""
        deadline = time.monotonic() + timeout_s
        while True:
            batch = []
            with self._cv:
                evs = self._events.get(rid)
                if evs:
                    batch = evs[:]
                    evs.clear()
                term = self._terms.get(rid)
                eof = self._eof
            for ev in batch:
                if ev.get("event") == "token":
                    on_event(ev)
            if term is not None:
                return term
            if eof:
                raise EngineUnavailable("engine exited while streaming")
            if poll is not None:
                poll()
            if time.monotonic() > deadline:
                raise EngineTimeout(f"request timed out after {timeout_s:.0f}s")
            with self._cv:
                self._cv.wait(0.05)

    def finish(self, rid):
        with self._cv:
            self._terms.pop(rid, None)
            self._events.pop(rid, None)

    # -- synchronous ops (ping / metrics / shutdown) ----------------------
    def op(self, op, timeout_s):
        with self._op_lock:
            with self._cv:
                self._ops.pop(op, None)
            self._write({"op": op})
            deadline = time.monotonic() + timeout_s
            while True:
                with self._cv:
                    resp = self._ops.get(op)
                    if resp is not None:
                        return resp
                    if self._eof:
                        raise EngineUnavailable("engine exited")
                    self._cv.wait(0.05)
                if time.monotonic() > deadline:
                    raise EngineTimeout(f"{op}: engine did not answer in {timeout_s:.0f}s")

    def shutdown(self, timeout_s=15.0):
        try:
            if self.p.poll() is None:
                self._write({"op": "shutdown"})
                try:
                    self.p.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self.p.terminate()
                    try:
                        self.p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.p.kill()
                        self.p.wait(timeout=5)
        except (OSError, EngineUnavailable):
            try:
                self.p.kill()
                self.p.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        finally:
            for f in (self.p.stdin, self.p.stdout):
                try:
                    f.close()
                except (OSError, ValueError):
                    pass


# ---------------------------------------------------------------- tokenizer
def load_tokenizer(model_path):
    """Import tools/sx-tokenizer.py and return its Tokenizer (standard library)."""
    import importlib.util
    path = os.path.join(HERE, "sx-tokenizer.py")
    spec = importlib.util.spec_from_file_location("sx_tokenizer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok = mod.Tokenizer(model_path)
    # id -> decoded text for the completion `text` field.
    inv = {v: k for k, v in tok.byte_encoder.items()}
    id2tok = {v: k for k, v in tok.vocab.items()}
    added = {i: c for c, i in tok.added}

    def decode(ids):
        buf = bytearray()

        def flush(out):
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        pieces = []
        for i in ids:
            if i in added:
                flush(pieces)
                pieces.append(added[i])
            else:
                sym = id2tok.get(i)
                if sym is None:
                    continue
                try:
                    for ch in sym:
                        buf.append(inv[ch])
                except KeyError:
                    flush(pieces)
                    pieces.append(sym)
        flush(pieces)
        return "".join(pieces)

    return tok, decode


# ----------------------------------------------------------------- service
class Service:
    def __init__(self, engine, tok, decode, cfg, log):
        self.engine = engine
        self.tok = tok
        self.decode = decode
        self.cfg = cfg
        self.log = log
        self.lock = threading.Lock()
        self.inflight = 0
        self.last_request = None       # iso string
        self.last_request_mono = None
        self.started = time.monotonic()

    def admit(self):
        with self.lock:
            if self.inflight >= self.cfg.max_queue:
                return False
            self.inflight += 1
            return True

    def release(self):
        with self.lock:
            if self.inflight > 0:
                self.inflight -= 1

    def mark_request(self):
        with self.lock:
            self.last_request = now_iso()
            self.last_request_mono = time.monotonic()

    def snapshot_inflight(self):
        with self.lock:
            return self.inflight


def cancel_and_reap(svc, rid):
    """Cancel the engine request, then release the admission slot when its
    terminal line arrives (cooperative cancel can take a few seconds while the
    current NPU stage finishes; the HTTP response must not wait for it)."""
    svc.engine.cancel(rid)

    def reap():
        try:
            svc.engine.wait_terminal(rid, svc.cfg.cancel_wait, None)
        except (EngineTimeout, EngineUnavailable):
            pass
        finally:
            svc.engine.finish(rid)
            svc.release()
    threading.Thread(target=reap, name="cancel-reap", daemon=True).start()


def client_gone(conn):
    """True if the peer closed the connection (HTTP request already read)."""
    try:
        r, _, _ = select.select([conn], [], [], 0)
    except (OSError, ValueError):
        return True
    if not r:
        return False
    try:
        data = conn.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True
    return data == b""


# ------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "sx-server/1.0"

    def log_message(self, fmt, *args):      # the service log is the log
        pass

    @property
    def svc(self):
        return self.server.service

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _err(self, code, message, typ="invalid_request_error", param=None):
        self._send(code, {"error": {"message": message, "type": typ,
                                    "param": param, "code": None}})

    # -- GET --------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/healthz":
            self._healthz()
        elif path == "/metrics":
            self._metrics()
        else:
            self._err(404, f"unknown path {path}", "not_found_error")

    def _healthz(self):
        svc = self.svc
        try:
            p = svc.engine.op("ping", 5.0)
            alive = True
            code = 200
            status = "ok"
        except (EngineUnavailable, EngineTimeout) as e:
            p = {"error": str(e)}
            alive = False
            code = 503
            status = "unhealthy"
        with svc.lock:
            last = svc.last_request
            last_mono = svc.last_request_mono
            inflight = svc.inflight
        self._send(code, {
            "status": status,
            "engine_alive": alive,
            "engine_pid": svc.engine.p.pid,
            "queue_depth": p.get("queue_depth"),
            "in_flight": p.get("in_flight"),
            "http_in_flight": inflight,
            "queue_limit": svc.cfg.max_queue,
            "last_request": last,
            "last_request_age_s": (round(time.monotonic() - last_mono, 3)
                                   if last_mono else None),
            "uptime_s": round(time.monotonic() - svc.started, 1),
            "error": p.get("error"),
        })

    def _metrics(self):
        svc = self.svc
        try:
            snap = svc.engine.op("metrics", 10.0)
        except (EngineUnavailable, EngineTimeout) as e:
            self._send(503, {"error": {"message": f"engine unavailable: {e}",
                                       "type": "server_error"}})
            return
        self._send(200, snap)

    # -- POST -------------------------------------------------------------
    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in ("/v1/completions", "/v1/chat/completions"):
            self._err(404, f"unknown path {path}", "not_found_error")
            return
        cfg = self.svc.cfg
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._err(400, "empty request body")
            return
        if length > cfg.max_request_bytes:
            self._err(400, f"request body too large (> {cfg.max_request_bytes} bytes)")
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self._err(400, f"bad json: {e}")
            return
        if not isinstance(body, dict):
            self._err(400, "body must be a json object")
            return
        # temperature is greedy-only: never silently ignore it.
        if "temperature" in body:
            temp = body["temperature"]
            if not isinstance(temp, (int, float)) or isinstance(temp, bool) or temp != 0:
                self._err(400, "greedy only", "invalid_request_error", "temperature")
                return
        try:
            max_tokens = int(body.get("max_tokens", 16))
        except (TypeError, ValueError):
            self._err(400, "max_tokens must be an integer")
            return
        if not (1 <= max_tokens <= MAX_ENGINE_N):
            self._err(400, f"max_tokens must be in 1..{MAX_ENGINE_N}")
            return
        stop = body.get("stop")
        if stop is None:
            stops = []
        elif isinstance(stop, str):
            stops = [stop]
        elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
            stops = list(stop)
        else:
            self._err(400, "stop must be a string or a list of strings")
            return
        if path.endswith("chat/completions"):
            prompt, err = self._chat_prompt(body)
            chat = True
        else:
            prompt = body.get("prompt")
            chat = False
            err = None if (isinstance(prompt, str) and prompt) else \
                "prompt must be a non-empty string"
        if err:
            self._err(400, err)
            return
        model = body.get("model") or cfg.model_name
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            self._err(400, "stream must be a boolean")
            return
        if stream:
            self._run_stream(chat, model, prompt, max_tokens, stops)
        else:
            self._run(chat, model, prompt, max_tokens, stops)

    def _chat_prompt(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return None, "messages must be a non-empty list"
        parts = []
        for m in msgs:
            if not isinstance(m, dict):
                return None, "each message must be an object"
            role = m.get("role")
            content = m.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                return None, "each message needs string role and content"
            parts.append(f"{role}: {content}")
        return "\n".join(parts), None

    # -- SSE --------------------------------------------------------------
    def _sse(self, obj):
        try:
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")
                             .encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _sse_done(self):
        try:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _object_name(self, chat):
        return "chat.completion.chunk" if chat else "text_completion.chunk"

    def _run_stream(self, chat, model, prompt, max_tokens, stops):
        svc = self.svc
        cfg = svc.cfg
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        if not svc.admit():
            svc.log.line(id=rid, status="rejected", reason="queue_full",
                         prompt_tokens="?", first="?", n=max_tokens, e2e=0.0,
                         stream=True)
            self._err(503, f"queue full (max {cfg.max_queue})", "rate_limit_error")
            return
        t0 = time.monotonic()
        deferred = [False]
        try:
            svc.mark_request()
            try:
                svc.engine.submit(rid, prompt, max_tokens, stream=True)
            except EngineUnavailable as e:
                svc.log.line(id=rid, status="engine_down", error=str(e), stream=True)
                self._err(503, f"engine unavailable: {e}", "server_error")
                return
            # SSE headers first; the first data chunk is sent only after the
            # first engine token event arrives (no fabricated early delta).
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            state = {"tokens": [], "sent": "", "stop_hit": False}
            finish = ["length"]

            def on_token(ev):
                if state["stop_hit"]:
                    return
                try:
                    state["tokens"].append(int(ev["token"]))
                except (KeyError, TypeError, ValueError):
                    return
                full = svc.decode(state["tokens"])
                if stops:
                    cut = None
                    for s in stops:
                        idx = full.find(s)
                        if idx >= 0 and (cut is None or idx < cut):
                            cut = idx
                    if cut is not None:
                        keep = 0
                        for k in range(len(state["tokens"]) + 1):
                            if len(svc.decode(state["tokens"][:k])) <= cut:
                                keep = k
                            else:
                                break
                        state["tokens"] = state["tokens"][:keep]
                        trunc = svc.decode(state["tokens"])
                        delta = trunc[len(state["sent"]):]
                        state["sent"] = trunc
                        state["stop_hit"] = True
                        finish[0] = "stop"
                        if delta:
                            self._sse({"id": rid, "object": self._object_name(chat),
                                       "created": int(time.time()), "model": model,
                                       "choices": [{"text": delta, "index": 0,
                                                    "finish_reason": None}]})
                        return
                delta = full[len(state["sent"]):]
                state["sent"] = full
                if delta:
                    self._sse({"id": rid, "object": self._object_name(chat),
                               "created": int(time.time()), "model": model,
                               "choices": [{"text": delta, "index": 0,
                                            "finish_reason": None}]})

            gone = [False]

            def poll():
                if client_gone(self.connection):
                    gone[0] = True
                    raise ClientGone("client disconnected")

            try:
                term = svc.engine.stream(rid, cfg.timeout, on_token, poll)
            except ClientGone:
                deferred[0] = True
                cancel_and_reap(svc, rid)
                e2e = time.monotonic() - t0
                svc.log.line(id=rid, status="client_disconnect", prompt_tokens="?",
                             first="?", n=max_tokens, e2e=round(e2e, 3),
                             stream=True)
                return
            except EngineTimeout:
                deferred[0] = True
                cancel_and_reap(svc, rid)
                e2e = time.monotonic() - t0
                svc.log.line(id=rid, status="timeout", prompt_tokens="?",
                             first="?", n=max_tokens, e2e=round(e2e, 3), stream=True)
                self._sse({"error": {"message":
                                     f"request timed out after {cfg.timeout:.0f}s",
                                     "type": "timeout_error"}})
                self._sse_done()
                return
            finally:
                if not deferred[0]:
                    svc.engine.finish(rid)
            e2e = time.monotonic() - t0
            status = term.get("status")
            if status != "ok":
                msg = term.get("error") or f"engine status {status}"
                svc.log.line(id=rid, status="error", stage=term.get("stage"),
                             error=msg, n=max_tokens, e2e=round(e2e, 3),
                             stream=True)
                self._sse({"error": {"message": msg, "type": "server_error"}})
                self._sse_done()
                return
            first = int(term["first"])
            # terminal tokens are the same post-first list the events carried.
            # Reconcile once anyway: if no token events arrived (e.g. the
            # proc fallback decode path has no streaming), emit the remaining
            # text as one delta so the streamed text still equals
            # decode(sx.tokens).
            streamed = state["tokens"]
            term_tokens = [int(x) for x in term.get("tokens", [])]
            if finish[0] == "stop":
                final_tokens = state["tokens"]
            else:
                final_tokens = streamed if streamed else term_tokens
            full = svc.decode(final_tokens)
            delta = full[len(state["sent"]):]
            if delta:
                self._sse({"id": rid, "object": self._object_name(chat),
                           "created": int(time.time()), "model": model,
                           "choices": [{"text": delta, "index": 0,
                                        "finish_reason": None}]})
                state["sent"] = full
            stages = term.get("stages") or {}
            pt = stages.get("embed_tokens")
            if pt is None:
                try:
                    pt = len(svc.tok.encode(prompt))
                except (ValueError, KeyError):
                    pt = None
            ct = len(final_tokens)
            payload = {
                "id": rid,
                "object": "chat.completion.chunk" if chat else "text_completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"text": "", "index": 0, "finish_reason": finish[0]}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                          "total_tokens": (pt + ct) if pt is not None else None},
                "sx": {"tokens": final_tokens, "first_token": first,
                       "prefill_s": term.get("prefill_s"),
                       "decode_s": term.get("decode_s")},
            }
            self._sse(payload)
            self._sse_done()
            svc.log.line(id=rid, status="ok", prompt_tokens=pt, first=first,
                         n=max_tokens, e2e=round(e2e, 3), stream=True,
                         prefill_s=term.get("prefill_s"),
                         decode_s=term.get("decode_s"))
        finally:
            if not deferred[0]:
                svc.release()
            with svc.lock:
                svc.last_request = now_iso()
                svc.last_request_mono = time.monotonic()

    def _run(self, chat, model, prompt, max_tokens, stops):
        svc = self.svc
        cfg = svc.cfg
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        if not svc.admit():
            svc.log.line(id=rid, status="rejected", reason="queue_full",
                         prompt_tokens="?", first="?", n=max_tokens,
                         e2e=0.0)
            self._err(503, f"queue full (max {cfg.max_queue})", "rate_limit_error")
            return
        t0 = time.monotonic()
        deferred = [False]     # cancellation path releases the slot from a reaper
        try:
            svc.mark_request()
            try:
                svc.engine.submit(rid, prompt, max_tokens)
            except EngineUnavailable as e:
                svc.log.line(id=rid, status="engine_down", error=str(e))
                self._err(503, f"engine unavailable: {e}", "server_error")
                return
            gone = [False]

            def poll():
                if client_gone(self.connection):
                    gone[0] = True
                    raise ClientGone("client disconnected")

            try:
                term = svc.engine.wait_terminal(rid, cfg.timeout, poll)
            except ClientGone:
                deferred[0] = True
                cancel_and_reap(svc, rid)
                e2e = time.monotonic() - t0
                svc.log.line(id=rid, status="client_disconnect", prompt_tokens="?",
                             first="?", n=max_tokens, e2e=round(e2e, 3))
                svc.log.line(id=rid, status="cancelled_sent", reason="client_disconnect")
                return
            except EngineTimeout:
                deferred[0] = True
                cancel_and_reap(svc, rid)
                e2e = time.monotonic() - t0
                svc.log.line(id=rid, status="timeout", prompt_tokens="?",
                             first="?", n=max_tokens, e2e=round(e2e, 3))
                if not client_gone(self.connection):
                    self._err(504, f"request timed out after {cfg.timeout:.0f}s",
                              "timeout_error")
                return

            svc.engine.finish(rid)
            e2e = time.monotonic() - t0
            status = term.get("status")
            if status == "busy":
                svc.log.line(id=rid, status="rejected_engine_busy",
                             prompt_tokens="?", first="?", n=max_tokens,
                             e2e=round(e2e, 3))
                self._err(503, term.get("error") or "engine busy", "rate_limit_error")
                return
            if status == "cancelled":
                svc.log.line(id=rid, status="cancelled", prompt_tokens="?",
                             first="?", n=max_tokens, e2e=round(e2e, 3))
                self._err(500, "request cancelled by engine", "server_error")
                return
            if status != "ok":
                msg = term.get("error") or "engine error"
                stage = term.get("stage")
                svc.log.line(id=rid, status="error", stage=stage, error=msg,
                             prompt_tokens="?", first="?", n=max_tokens,
                             e2e=round(e2e, 3))
                self._err(500, f"{stage}: {msg}" if stage else msg, "server_error")
                return

            first = int(term["first"])
            toks = [int(x) for x in term.get("tokens", [])]
            stages = term.get("stages") or {}
            pt = stages.get("embed_tokens")
            if pt is None:
                try:
                    pt = len(svc.tok.encode(prompt))
                except (ValueError, KeyError):
                    pt = None
            # One accounting convention for the whole service: a completion is
            # the engine's post-first tokens (the same list as `sx.tokens`);
            # the first generated token is reported separately as
            # `sx.first_token`. Therefore text == decode(sx.tokens) and
            # usage.completion_tokens == len(sx.tokens), with `max_tokens`
            # being the engine's n (post-first budget). The first token is NOT
            # folded into the completion text.
            tokens = toks
            text = svc.decode(tokens)
            finish = "length"
            if stops:
                cut = None
                for s in stops:
                    idx = text.find(s)
                    if idx >= 0 and (cut is None or idx < cut):
                        cut = idx
                if cut is not None:
                    keep = 0
                    for k in range(len(tokens) + 1):
                        if len(svc.decode(tokens[:k])) <= cut:
                            keep = k
                        else:
                            break
                    tokens = tokens[:keep]
                    text = svc.decode(tokens)
                    finish = "stop"
            completion_tokens = len(tokens)
            resp = {
                "id": rid,
                "object": "chat.completion" if chat else "text_completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"text": text, "index": 0, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": completion_tokens,
                    "total_tokens": (pt + completion_tokens) if pt is not None else None,
                },
                "sx": {
                    "tokens": tokens,
                    "first_token": first,
                    "prefill_s": term.get("prefill_s"),
                    "decode_s": term.get("decode_s"),
                },
            }
            svc.log.line(id=rid, status="ok", prompt_tokens=pt, first=first,
                         n=max_tokens, e2e=round(e2e, 3),
                         prefill_s=term.get("prefill_s"),
                         decode_s=term.get("decode_s"))
            if not self._send(200, resp):
                svc.log.line(id=rid, status="client_gone_after_ok")
        finally:
            if not deferred[0]:
                svc.release()
            with svc.lock:
                svc.last_request = now_iso()
                svc.last_request_mono = time.monotonic()


# ------------------------------------------------------------------- main
def _acquire_lock(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def _engine_lock_free(path):
    """True if no other engine holds the flock (engine takes it at startup)."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="HTTP service for sx-engine.py (stdlib only; greedy, "
                    "single-sequence, fixed 512-token context).")
    ap.add_argument("--host", default=os.environ.get("SX_SERVER_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("SX_SERVER_PORT", "8088")))
    ap.add_argument("--timeout", type=float,
                    default=float(os.environ.get("SX_SERVER_TIMEOUT", "120")),
                    help="per-request timeout in seconds (default 120)")
    ap.add_argument("--max-queue", type=int,
                    default=int(os.environ.get("SX_MAX_QUEUE", "8")),
                    help="max concurrent/in-queue requests before 503 "
                         "(default SX_MAX_QUEUE or 8)")
    ap.add_argument("--log", default=os.environ.get("SX_SERVER_LOG", "/tmp/sx-server.log"))
    ap.add_argument("--engine-log",
                    default=os.environ.get("SX_SERVER_ENGINE_LOG",
                                           "/tmp/sx-server-engine.log"))
    ap.add_argument("--engine-bin", default=os.environ.get("SX_ENGINE_BIN", DEFAULT_ENGINE))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-name", default=os.environ.get("SX_SERVER_MODEL_NAME",
                                                           "qwen3-1.7b-sx-greedy"))
    ap.add_argument("--lock", default=os.environ.get("SX_SERVER_LOCK", "/tmp/sx-server.lock"))
    ap.add_argument("--engine-lock", default=os.environ.get("SX_LOCK", "/tmp/sx-engine.lock"))
    ap.add_argument("--engine-start-timeout", type=float,
                    default=float(os.environ.get("SX_SERVER_START_TIMEOUT", "180")))
    args = ap.parse_args(argv)
    args.max_request_bytes = int(os.environ.get("SX_SERVER_MAX_BODY", "1048576"))
    args.cancel_wait = max(30.0, min(args.timeout, 600.0))

    # one HTTP service per lock file; one engine per engine lock.
    lock_fd = _acquire_lock(args.lock)
    if lock_fd is None:
        sys.stderr.write(f"sx-server: another instance holds {args.lock}; refusing to start\n")
        return 2
    if not _engine_lock_free(args.engine_lock):
        sys.stderr.write(f"sx-server: engine lock {args.engine_lock} is held by another "
                         f"engine; refusing to start\n")
        os.close(lock_fd)
        return 2

    try:
        log = FileLog(args.log)
    except OSError as e:
        sys.stderr.write(f"sx-server: cannot open log {args.log}: {e}\n")
        os.close(lock_fd)
        return 2
    try:
        engine_log = open(args.engine_log, "a", buffering=1, encoding="utf-8")
    except OSError as e:
        sys.stderr.write(f"sx-server: cannot open engine log {args.engine_log}: {e}\n")
        os.close(lock_fd)
        return 2

    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    env = dict(os.environ)
    env["SX_MAX_QUEUE"] = str(args.max_queue)
    env.setdefault("LD_LIBRARY_PATH", "/opt/xilinx/xrt/lib:/opt/rocm/lib")
    engine = Engine([sys.executable, args.engine_bin], env, engine_log)
    log.line(event="startup", engine_pid=engine.p.pid, host=args.host,
             port=args.port, max_queue=args.max_queue, timeout=args.timeout)
    try:
        engine.op("ping", args.engine_start_timeout)
    except (EngineTimeout, EngineUnavailable) as e:
        sys.stderr.write(f"sx-server: engine did not become ready: {e}\n")
        log.line(event="startup_failed", error=str(e))
        engine.shutdown(5)
        engine_log.close()
        log.close()
        os.close(lock_fd)
        return 2
    try:
        tok, decode = load_tokenizer(args.model)
    except Exception as e:                                        # noqa: BLE001
        sys.stderr.write(f"sx-server: tokenizer load failed: {e}\n")
        log.line(event="startup_failed", error=f"tokenizer: {e}")
        engine.shutdown(5)
        engine_log.close()
        log.close()
        os.close(lock_fd)
        return 2

    svc = Service(engine, tok, decode, args, log)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    httpd.allow_reuse_address = True
    httpd.service = svc
    log.line(event="listening", url=f"http://{args.host}:{args.port}")

    stop = threading.Event()

    def _sig(signum, frame):
        stop.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    th = threading.Thread(target=httpd.serve_forever, name="http", daemon=True)
    th.start()
    engine_dead_logged = False
    try:
        while not stop.is_set():
            if not engine.alive() and not engine_dead_logged:
                log.line(event="engine_exited", rc=engine.p.returncode)
                engine_dead_logged = True
            stop.wait(0.3)
    finally:
        log.line(event="stopping", inflight=svc.snapshot_inflight())
        httpd.shutdown()
        httpd.server_close()
        engine.shutdown(20)
        log.line(event="stopped")
        engine_log.close()
        log.close()
        os.close(lock_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
