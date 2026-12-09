"""engine-serve: two llama-server backends behind one endpoint, with a document-keyed
KV cache on disk.

    python3 -m engine.cli.serve --config serve.json

The config names the backends, the model fingerprint the KV files belong to, and the
router's cache state directory:

    {
      "listen": {"host": "127.0.0.1", "port": 8080},
      "fingerprint": {"model_sha256": "...", "build_id": "...", "ctx": 262144, "kv_type": "f16"},
      "cache": {"state_path": "/tmp/engine-serve/index.json", "budget_bytes": 42949672960},
      "limits": {"queue_max": 32, "queue_timeout_s": 30},
      "upstreams": [
        {"name": "host-a", "url": "http://127.0.0.1:28471", "save_dir": "/tmp/slots", "local": true, "slots": 2},
        {"name": "host-b", "url": "http://10.0.0.2:28471", "save_dir": "/tmp/slots", "local": false,
         "plan": {"slots": 1, "ctx_per_slot": 262144, "fa": "on"}}
      ]
    }

An upstream may carry either a bare `slots` integer or a `plan` (which also states how much
context each slot got, and whether FA was on). A plan overrides `slots` and is **verified
against the backend's own `/props` at startup**: if the backend reports a different slot
count or a different `n_ctx`, the router refuses to start instead of sending requests into
slots that do not exist. A backend that is merely down is a warning, not a refusal -- the
router is built to route around one (S4 A4). `fa` is not observable from `/props`, so it is
recorded but not verified.

`local` means *this* process can see that directory (so it can delete evicted files and
check sizes). A remote node's files are still restorable; only eviction is skipped there,
which is reported in /stats.

Requests: POST /completion, the body is passed through unchanged except `cache_prompt`,
which is forced on. Send `X-Doc-Id: <id>` to opt into the disk cache; without it the
request is a plain least-pending forward. `"stream": true` is answered as SSE, with a
`: beat` comment every `stream.beat_s` seconds so a long prefill cannot look like a hang.

`limits` bounds the waiting line: `queue_max` requests may wait, each for at most
`queue_timeout_s`. Beyond either bound the answer is **503 with `Retry-After`**, decided
before a single response byte is written -- for a streamed request that means before the
SSE header, not a 200 followed by silence (ADR-0029).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Tuple

from engine.serve.kvstore import Fingerprint, KvDiskStore
from engine.serve.router import QueueFull, Router, SlotTimeout
from engine.serve.upstream import Upstream, UpstreamError


def _plan_of(u: dict) -> Optional[dict]:
    """Validate one upstream's `plan` block; None when the config gave a bare `slots`."""
    plan = u.get("plan")
    if plan is None:
        return None
    name = u.get("name")
    extra = set(plan) - {"slots", "ctx_per_slot", "fa"}
    if extra:
        raise ValueError("upstream %r: unknown plan keys %s" % (name, sorted(extra)))
    slots = int(plan.get("slots") or 0)
    ctx = int(plan.get("ctx_per_slot") or 0)
    if slots < 1 or ctx < 1:
        raise ValueError("upstream %r: plan needs slots >= 1 and ctx_per_slot >= 1" % name)
    fa = plan.get("fa", "off")
    if fa not in ("on", "off"):
        raise ValueError("upstream %r: plan fa must be 'on' or 'off', got %r" % (name, fa))
    return {"slots": slots, "ctx_per_slot": ctx, "fa": fa}


def build_router(cfg: dict) -> Router:
    fp = Fingerprint(**cfg["fingerprint"])
    cache = cfg.get("cache") or {}
    state_path = cache.get("state_path") or "engine-serve-index.json"
    budget = int(cache.get("budget_bytes") or 0)
    ups = []
    for u in cfg["upstreams"]:
        plan = _plan_of(u)
        ups.append(Upstream(name=u["name"], base_url=u["url"], save_dir=u.get("save_dir"),
                            local=bool(u.get("local", False)),
                            slots=plan["slots"] if plan else int(u.get("slots", 1)),
                            plan=plan))
    stores = {}
    for u in ups:
        if budget and u.save_dir:
            stores[u.name] = KvDiskStore(node=u.name, save_dir=u.save_dir, state_path=state_path,
                                         budget_bytes=budget, local=u.local)
    limits = cfg.get("limits") or {}
    return Router(upstreams=ups, fingerprint=fp, stores=stores,
                  queue_max=int(limits.get("queue_max", 32)),
                  queue_timeout_s=float(limits.get("queue_timeout_s", 30.0)))


def check_plans(router: Router) -> Tuple[List[str], List[str]]:
    """Compare each plan with what the backend reports about itself: (mismatches, unreachable).

    A mismatch is a configuration error -- the backend was started with something other
    than the plan says -- and the caller refuses to start, because a plan sized for four
    slots against a two-slot backend sends requests into slots that are not there. An
    unreachable backend is an outage, and the router is built to route around one (S4 A4),
    so it is a warning. Everything comes from the backend's own `/props`; the plan is never
    taken on trust.
    """
    mismatches: List[str] = []
    unreachable: List[str] = []
    for u in router.upstreams:
        if not u.plan:
            continue
        props = u.props()
        if not props:
            unreachable.append("%s: /props did not answer, plan not verified" % u.name)
            continue
        n_slots = props.get("total_slots")
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        if n_slots is None:
            unreachable.append("%s: /props reports no total_slots, slot count not verified"
                               % u.name)
        elif n_slots != u.plan["slots"]:
            mismatches.append("%s: plan says %d slots, backend reports %s"
                              % (u.name, u.plan["slots"], n_slots))
        if n_ctx is None:
            unreachable.append("%s: /props reports no n_ctx, context not verified" % u.name)
        elif n_ctx != u.plan["ctx_per_slot"]:
            mismatches.append("%s: plan says %d tokens per slot, backend reports %s"
                              % (u.name, u.plan["ctx_per_slot"], n_ctx))
    return mismatches, unreachable


def _log_request(rec: dict) -> None:
    """One JSON line per request: enough to compute latency, rates and cache behaviour."""
    sys.stderr.write("req " + json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")


class _Beat:
    """Keep a silent SSE stream alive with a comment frame every `every` seconds.

    A 235K prefill says nothing for 19.2 minutes, and clients give up on a request that has
    been silent (a desktop webview drops it at 60 s). SSE comments are ignored by every
    conforming client, so they cost the client nothing -- unlike a data frame, which every
    client would have to know to skip.
    """

    def __init__(self, write, every: float):
        self._write = write
        self._every = every
        self._last = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.on_gone = None       # set by _stream: aborts the upstream when a beat fails

    def _run(self) -> None:
        while not self._stop.is_set():
            remaining = self._last + self._every - time.time()
            if remaining > 0:
                if self._stop.wait(remaining):
                    return
                continue
            try:
                self._write(b": beat\n\n")
            except Exception:  # noqa: BLE001 - the client left with nothing else to write
                if self.on_gone is not None:
                    self.on_gone()      # a silent prefill would otherwise run to completion
                return
            self._last = time.time()

    def touch(self) -> None:
        self._last = time.time()

    def start(self) -> None:
        if self._every > 0:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class Handler(BaseHTTPRequestHandler):
    router: Router = None  # set by main()
    beat_s: float = 5.0    # SSE comment interval while the backend is quiet; also bounds
                           # how late a vanished client is noticed (ADR-0029)
    protocol_version = "HTTP/1.1"   # needed for a response without Content-Length
    server_version = "engine-serve/0.1"

    def log_message(self, fmt, *args):  # noqa: D401 - quieter than the default
        sys.stderr.write("serve %s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, code: int, payload: dict, headers: Optional[dict] = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _busy(self, exc) -> None:
        """503 with a Retry-After: the answer a request deserves when it cannot be served.

        Saying "come back in N seconds" is the difference between a queue and a hang -- the
        client can retry on the same connection budget instead of timing out and guessing.
        """
        retry = max(1, int(round(self.router.queue_timeout_s)))
        return self._send(503, {"error": str(exc), "waiting": getattr(exc, "waiting", None),
                                "retry_after_s": retry},
                          headers={"Retry-After": str(retry)})

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"ok": True})
        if self.path.startswith("/stats"):
            return self._send(200, self.router.stats())
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/completion"):
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError:
            return self._send(400, {"error": "body is not JSON"})
        doc_id = self.headers.get("X-Doc-Id") or None
        if payload.get("stream") is True:
            return self._stream(payload, doc_id)
        try:
            resp = self.router.handle_completion(payload, doc_id=doc_id)
        except (QueueFull, SlotTimeout) as exc:
            return self._busy(exc)
        except UpstreamError as exc:
            return self._send(502, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            return self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc)})
        return self._send(200, resp)

    def _stream(self, payload: dict, doc_id) -> None:
        """Forward SSE. No Content-Length and no chunked framing: the body ends when the
        connection closes, which keeps one hand-rolled protocol detail out of the path.

        Admission happens before any header goes out, so a full pool answers 503 rather than
        a 200 followed by nothing.
        """
        lock = threading.Lock()

        def write_out(data: bytes) -> None:
            with lock:
                self.wfile.write(data)
                self.wfile.flush()

        beat = _Beat(write_out, self.beat_s)
        try:
            gen = self.router.open_stream(
                payload, doc_id=doc_id,
                on_upstream=lambda s: setattr(beat, "on_gone", s.abort))
        except (QueueFull, SlotTimeout) as exc:
            return self._busy(exc)

        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()

        beat.start()
        try:
            for chunk in gen:
                beat.touch()
                write_out(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                      # the client left; closing `gen` cancels upstream
        except OSError as exc:
            sys.stderr.write("serve: stream failed: %s\n" % exc)
        except Exception as exc:  # noqa: BLE001 - headers are out, so this is a truncation
            sys.stderr.write("serve: stream failed: %s: %s\n" % (type(exc).__name__, exc))
        finally:
            try:
                gen.close()           # GeneratorExit -> upstream closed, slot released
            except Exception:  # noqa: BLE001 - the request is already over
                pass
            beat.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)

    with open(a.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    try:
        router = build_router(cfg)
    except (KeyError, ValueError) as exc:
        print("serve: bad config: %s" % exc, file=sys.stderr)
        return 2
    Handler.router = router
    Handler.beat_s = float((cfg.get("stream") or {}).get("beat_s", 5.0))
    router.log_request = _log_request

    mismatches, unreachable = check_plans(router)
    for w in unreachable:
        print("serve: warning: %s" % w, file=sys.stderr)
    if mismatches:
        for m in mismatches:
            print("serve: plan mismatch: %s" % m, file=sys.stderr)
        print("serve: refusing to start -- restart the backend with the plan's flags, or fix "
              "the plan", file=sys.stderr)
        return 2

    listen = cfg.get("listen") or {}
    host = a.host or listen.get("host", "127.0.0.1")
    port = a.port or int(listen.get("port", 8080))
    httpd = ThreadingHTTPServer((host, port), Handler)
    print("engine-serve on http://%s:%d -> %s" % (host, port,
                                                  ", ".join(u.name for u in router.upstreams)))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())


