"""Policy: which backend serves a request, and whether its KV comes from disk.

Two rules, both measured rather than assumed:

* **One in-flight request per backend.** Each llama-server runs `-np 1`; P3-B showed
  that piling streams onto one box's bus makes aggregate throughput *worse*
  (32k slots: np=8 totals 19.64 t/s against np=1's 21.56). Concurrency therefore has
  to come from a second box, not from a second slot.
* **A document sticks to one backend.** The KV file for that document was written by
  that node's llama-server into that node's disk; restoring it anywhere else is not
  possible, so affinity is a correctness requirement, not a preference.

Nothing here predicts speed. It forwards, records, and lets the caller read the
timings back.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from engine.serve.kvstore import Fingerprint, KvDiskStore
from engine.serve.upstream import Upstream, UpstreamError


@dataclass
class Router:
    upstreams: List[Upstream]
    fingerprint: Fingerprint
    stores: Dict[str, KvDiskStore] = field(default_factory=dict)  # node name -> store
    sticky: bool = True
    health_ttl_s: float = 2.0
    _doc_node: Dict[str, str] = field(default_factory=dict, repr=False)
    _locks: Dict[str, threading.Lock] = field(default_factory=dict, repr=False)
    _health_at: Dict[str, float] = field(default_factory=dict, repr=False)
    _health_ok: Dict[str, bool] = field(default_factory=dict, repr=False)
    _rr: int = 0

    def __post_init__(self) -> None:
        self._locks = {u.name: threading.Lock() for u in self.upstreams}

    # -- liveness ---------------------------------------------------------
    def alive(self, up: Upstream) -> bool:
        now = time.time()
        if now - self._health_at.get(up.name, 0.0) < self.health_ttl_s:
            return self._health_ok.get(up.name, False)
        ok = up.health()
        self._health_at[up.name] = now
        self._health_ok[up.name] = ok
        return ok

    # -- selection --------------------------------------------------------
    def pick(self, doc_id: Optional[str] = None) -> Upstream:
        if doc_id and self.sticky:
            name = self._doc_node.get(doc_id)
            up = next((u for u in self.upstreams if u.name == name), None)
            if up is not None and self.alive(up):
                return up
        candidates = [u for u in self.upstreams if self.alive(u)]
        if not candidates:
            raise UpstreamError("no upstream is healthy")
        base = self._rr
        self._rr = (self._rr + 1) % max(1, len(self.upstreams))
        order = {u.name: (i - base) % len(self.upstreams) for i, u in enumerate(self.upstreams)}
        up = min(candidates, key=lambda u: (u.pending, order[u.name]))
        if doc_id:
            self._doc_node[doc_id] = up.name
        return up

    # -- request ----------------------------------------------------------
    def handle_completion(self, payload: Dict[str, Any], doc_id: Optional[str] = None) -> Dict[str, Any]:
        up = self.pick(doc_id)
        store = self.stores.get(up.name) if doc_id else None
        key = store.key(self.fingerprint, doc_id) if store and doc_id else None

        up.pending += 1
        try:
            with self._locks[up.name]:
                restored = False
                if store is not None and key is not None and store.lookup(key, self.fingerprint):
                    try:
                        up.restore_slot(store.filename(key))
                        restored = True
                        store.touch(key)
                    except Exception:  # noqa: BLE001 - a broken cache file is a miss, not an error
                        store.forget(key)

                body = dict(payload)
                body["cache_prompt"] = True          # prefix match inside the restored slot
                resp = up.complete(body)

                cache = {"hit": restored}
                if store is not None and key is not None and not restored:
                    t0 = time.time()
                    try:
                        up.save_slot(store.filename(key))
                        timings = resp.get("timings") or {}
                        n = int(timings.get("prompt_n") or 0) + int(timings.get("predicted_n") or 0)
                        store.remember(key, store.filename(key), doc_id, self.fingerprint, n_tokens=n)
                        cache["saved"] = True
                        cache["evicted"] = store.evict()
                    except Exception as exc:  # noqa: BLE001 - saving is best effort
                        cache["saved"] = False
                        cache["save_error"] = str(exc)
                    cache["save_ms"] = round((time.time() - t0) * 1000.0, 1)
                resp["engine_cache"] = cache
                resp["engine_node"] = up.name
                return resp
        finally:
            up.pending -= 1

    # -- introspection ----------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        return {
            "fingerprint": self.fingerprint.as_dict(),
            "upstreams": [{"name": u.name, "pending": u.pending, "alive": self.alive(u)}
                          for u in self.upstreams],
            "cache": {name: s.stats() for name, s in self.stores.items()},
            "documents": len(self._doc_node),
        }
