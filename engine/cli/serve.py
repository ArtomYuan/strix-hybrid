"""engine-serve: two llama-server backends behind one endpoint, with a document-keyed
KV cache on disk.

    python3 -m engine.cli.serve --config serve.json

The config names the backends, the model fingerprint the KV files belong to, and the
router's cache state directory:

    {
      "listen": {"host": "127.0.0.1", "port": 8080},
      "fingerprint": {"model_sha256": "...", "build_id": "...", "ctx": 262144, "kv_type": "f16"},
      "cache": {"state_path": "/tmp/engine-serve/index.json", "budget_bytes": 42949672960},
      "upstreams": [
        {"name": "host-a", "url": "http://127.0.0.1:28471", "save_dir": "/tmp/slots", "local": true, "slots": 2},
        {"name": "host-b", "url": "http://10.0.0.2:28471", "save_dir": "/tmp/slots", "local": false, "slots": 2}
      ]
    }

`local` means *this* process can see that directory (so it can delete evicted files and
check sizes). A remote node's files are still restorable; only eviction is skipped there,
which is reported in /stats.

Requests: POST /completion, the body is passed through unchanged except `cache_prompt`,
which is forced on. Send `X-Doc-Id: <id>` to opt into the disk cache; without it the
request is a plain least-pending forward.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from engine.serve.kvstore import Fingerprint, KvDiskStore
from engine.serve.router import Router
from engine.serve.upstream import Upstream, UpstreamError


def build_router(cfg: dict) -> Router:
    fp = Fingerprint(**cfg["fingerprint"])
    cache = cfg.get("cache") or {}
    state_path = cache.get("state_path") or "engine-serve-index.json"
    budget = int(cache.get("budget_bytes") or 0)
    ups = [Upstream(name=u["name"], base_url=u["url"], save_dir=u.get("save_dir"),
                    local=bool(u.get("local", False)), slots=int(u.get("slots", 1)))
           for u in cfg["upstreams"]]
    stores = {}
    for u in ups:
        if budget and u.save_dir:
            stores[u.name] = KvDiskStore(node=u.name, save_dir=u.save_dir, state_path=state_path,
                                         budget_bytes=budget, local=u.local)
    return Router(upstreams=ups, fingerprint=fp, stores=stores)


class Handler(BaseHTTPRequestHandler):
    router: Router = None  # set by main()
    server_version = "engine-serve/0.1"

    def log_message(self, fmt, *args):  # noqa: D401 - quieter than the default
        sys.stderr.write("serve %s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
        try:
            resp = self.router.handle_completion(payload, doc_id=doc_id)
        except UpstreamError as exc:
            return self._send(502, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            return self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc)})
        return self._send(200, resp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)

    with open(a.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    router = build_router(cfg)
    Handler.router = router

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


