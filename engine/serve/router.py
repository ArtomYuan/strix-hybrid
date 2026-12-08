"""Policy: which backend serves a request, which slot it lands in, and whether its KV
comes from disk.

Three rules, each with a measurement behind it:

* **A document sticks to one backend.** Its KV file was written by that node's
  llama-server into that node's disk; restoring it anywhere else is impossible, so
  affinity is a correctness requirement, not a preference.
* **A backend may have several slots** (`-np 2 --kv-unified-per-slot 262144` buys two
  256K slots per box: 2 x 7.56 GiB of KV on top of 87.2 GiB of weights). Slots are
  granted through `SlotPool`, which prefers — but does not require — the slot whose last
  prompt shares the longest prefix with this one. llama.cpp's `cache_prompt` then only
  prefills the suffix.
* **Short requests do not queue behind long prefills.** A short request takes a free slot
  ahead of waiting long ones; with two slots that is the whole fast lane.

What this layer does *not* do: predict speeds, or move KV between boxes.
"""
from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from engine.serve.kvstore import Fingerprint, KvDiskStore
from engine.serve.upstream import Upstream, UpstreamError


class SlotPool:
    """N slots, a waiting line, short requests first, and a non-binding preference."""

    def __init__(self, slots: int):
        if slots < 1:
            raise ValueError("slots must be >= 1")
        self.slots = slots
        self._cv = threading.Condition()
        self._free = list(range(slots))
        self._waiting: List[Tuple[int, int, Optional[int]]] = []  # (short-tier, ticket, prefer)
        self._ticket = 0
        self._granted = 0

    # (short-tier, ticket, prefer) ordered short-first, then FIFO
    def acquire(self, prefer: Optional[int] = None, short: bool = False,
                timeout: Optional[float] = None) -> int:
        deadline = None if timeout is None else time.time() + timeout
        with self._cv:
            mine = (0 if short else 1, self._ticket, prefer)
            self._ticket += 1
            heapq.heappush(self._waiting, mine)
            while True:
                if self._free and self._waiting[0] == mine:
                    heapq.heappop(self._waiting)
                    slot = prefer if prefer in self._free else self._free[0]
                    self._free.remove(slot)
                    self._granted += 1
                    return slot
                if deadline is not None:
                    left = deadline - time.time()
                    if left <= 0:
                        self._waiting.remove(mine)
                        heapq.heapify(self._waiting)
                        raise TimeoutError("no slot became free")
                    self._cv.wait(left)
                else:
                    self._cv.wait()

    def release(self, slot: int) -> None:
        with self._cv:
            if slot not in self._free:
                self._free.append(slot)
                self._free.sort()
            self._cv.notify_all()

    def busy(self) -> int:
        return self.slots - len(self._free)

    def waiting(self) -> int:
        return len(self._waiting)


def _lcp(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Router:
    upstreams: List[Upstream]
    fingerprint: Fingerprint
    stores: Dict[str, KvDiskStore] = field(default_factory=dict)  # node name -> store
    sticky: bool = True
    health_ttl_s: float = 2.0
    short_chars: int = 32_000          # ~8K tokens; below this a request may jump the line
    _doc_node: Dict[str, str] = field(default_factory=dict, repr=False)
    _pools: Dict[str, SlotPool] = field(default_factory=dict, repr=False)
    _slot_prompt: Dict[str, List[str]] = field(default_factory=dict, repr=False)
    _health_at: Dict[str, float] = field(default_factory=dict, repr=False)
    _health_ok: Dict[str, bool] = field(default_factory=dict, repr=False)
    _rr: int = 0

    def __post_init__(self) -> None:
        self._pools = {u.name: SlotPool(u.slots) for u in self.upstreams}
        self._slot_prompt = {u.name: ["" for _ in range(u.slots)] for u in self.upstreams}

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
    def pick(self, doc_id: Optional[str] = None, short: bool = False) -> Upstream:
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
        if short:
            # a short request is better off on a box with no long prefill running: slots on
            # one box share the GPU, so a free slot is not isolation (S3 A7 measured 43 s)
            up = min(candidates, key=lambda u: (u.long_pending, u.pending, order[u.name]))
        else:
            up = min(candidates, key=lambda u: (u.pending, order[u.name]))
        if doc_id:
            self._doc_node[doc_id] = up.name
        return up

    def prefer_slot(self, up: Upstream, text: Optional[str]) -> Optional[int]:
        """The slot whose last prompt shares the longest prefix with this request."""
        if not text:
            return None
        best, best_len = None, 0
        empty = None
        for i, prev in enumerate(self._slot_prompt.get(up.name, [])):
            if not prev:
                if empty is None:
                    empty = i
                continue
            n = _lcp(prev, text)
            if n > best_len:
                best, best_len = i, n
        if best is None:
            return empty      # keep unrelated prompts in separate slots instead of thrashing one
        return best

    # -- request ----------------------------------------------------------
    def handle_completion(self, payload: Dict[str, Any], doc_id: Optional[str] = None) -> Dict[str, Any]:
        text = payload.get("prompt") if isinstance(payload.get("prompt"), str) else None
        short = text is not None and len(text) <= self.short_chars
        up = self.pick(doc_id, short=short)
        store = self.stores.get(up.name) if doc_id else None
        key = store.key(self.fingerprint, doc_id) if store and doc_id else None
        up.pending += 1
        if not short:
            up.long_pending += 1
        slot = up.slot
        try:
            slot = self._pools[up.name].acquire(prefer=self.prefer_slot(up, text), short=short)
            restored = False
            if store is not None and key is not None and store.lookup(key, self.fingerprint):
                try:
                    up.restore_slot(store.filename(key), slot)
                    restored = True
                    store.touch(key)
                except Exception:  # noqa: BLE001 - a broken cache file is a miss, not an error
                    store.forget(key)

            body = dict(payload)
            body["cache_prompt"] = True          # prefix match inside the chosen slot
            body["id_slot"] = slot
            resp = up.complete(body)

            cache = {"hit": restored, "slot": slot}
            if store is not None and key is not None and not restored:
                timings = resp.get("timings") or {}
                n = int(timings.get("prompt_n") or 0) + int(timings.get("predicted_n") or 0)
                ok, why = store.can_accept(n)
                if not ok:
                    # A remote node cannot free a file, so a save beyond its budget would
                    # leak forever. Refusing is the only honest option (ADR-0022 appendix).
                    cache["saved"] = False
                    cache["save_refused"] = why
                else:
                    t0 = time.time()
                    try:
                        up.save_slot(store.filename(key), slot)
                        store.remember(key, store.filename(key), doc_id, self.fingerprint,
                                       n_tokens=n, slot=slot)
                        cache["saved"] = True
                        cache["evicted"] = store.evict()
                    except Exception as exc:  # noqa: BLE001 - saving is best effort
                        cache["saved"] = False
                        cache["save_error"] = str(exc)
                    cache["save_ms"] = round((time.time() - t0) * 1000.0, 1)
            if text is not None:
                self._slot_prompt[up.name][slot] = text
            resp["engine_cache"] = cache
            resp["engine_node"] = up.name
            return resp
        finally:
            self._pools[up.name].release(slot)
            up.pending -= 1
            if not short:
                up.long_pending -= 1

    # -- introspection ----------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        return {
            "fingerprint": self.fingerprint.as_dict(),
            "upstreams": [{
                "name": u.name,
                "slots": u.slots,
                "plan": u.plan,
                "busy": self._pools[u.name].busy(),
                "waiting": self._pools[u.name].waiting(),
                "pending": u.pending,
                "alive": self.alive(u),
                "slot_prompt_chars": [len(p) for p in self._slot_prompt.get(u.name, [])],
            } for u in self.upstreams],
            "cache": {name: s.stats() for name, s in self.stores.items()},
            "documents": len(self._doc_node),
        }


