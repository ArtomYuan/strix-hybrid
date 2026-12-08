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
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from engine.serve.kvstore import Fingerprint, KvDiskStore
from engine.serve.upstream import Upstream, UpstreamError


def sse_payload(line: bytes) -> Optional[Dict[str, Any]]:
    """The JSON object on a `data:` line, or None for blanks, comments and `[DONE]`.

    This build ends a stream with a final `"stop": true` frame and never sends
    `data: [DONE]` (measured, e3/stream/probe-findings.md); both are understood here so the
    same code works against an OpenAI-compatible route.
    """
    s = line.strip()
    if not s.startswith(b"data:"):
        return None
    body = s[5:].strip()
    if not body or body == b"[DONE]":
        return None
    try:
        out = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def cache_state(cache: Dict[str, Any]) -> str:
    """One word for the log line: what the cache did for this request."""
    if cache.get("hit"):
        return "hit"
    if cache.get("saved"):
        return "saved"
    if cache.get("save_refused"):
        return "refused"
    if cache.get("save_error"):
        return "error"
    return "miss"


def timing_fields(timings: Dict[str, Any]) -> Dict[str, Any]:
    """The four numbers worth logging per request, normalised to rates."""
    pn, pms = timings.get("prompt_n"), timings.get("prompt_ms")
    gn, gms = timings.get("predicted_n"), timings.get("predicted_ms")
    return {
        "prompt_n": pn,
        "pp_tps": round(1000.0 * pn / pms, 1) if pn and pms else None,
        "gen_n": gn,
        "tg_tps": round(1000.0 * gn / gms, 1) if gn and gms else None,
    }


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
    log_request: Optional[Callable[[Dict[str, Any]], None]] = None  # one dict per request
    _doc_node: Dict[str, str] = field(default_factory=dict, repr=False)
    _pools: Dict[str, SlotPool] = field(default_factory=dict, repr=False)
    _slot_prompt: Dict[str, List[str]] = field(default_factory=dict, repr=False)
    _health_at: Dict[str, float] = field(default_factory=dict, repr=False)
    _health_ok: Dict[str, bool] = field(default_factory=dict, repr=False)
    _counters: Dict[str, int] = field(default_factory=dict, repr=False)
    _rr: int = 0

    def __post_init__(self) -> None:
        self._pools = {u.name: SlotPool(u.slots) for u in self.upstreams}
        self._slot_prompt = {u.name: ["" for _ in range(u.slots)] for u in self.upstreams}
        self._counters = {k: 0 for k in ("requests", "streams", "aborted", "cache_hits",
                                         "cache_saved", "cache_refused")}

    # -- accounting -------------------------------------------------------
    def _bump(self, *names: str) -> None:
        for n in names:
            self._counters[n] = self._counters.get(n, 0) + 1

    def _record(self, rec: Dict[str, Any]) -> None:
        """One line per request: counted, then handed to whoever wants to log it."""
        rec = dict(rec)
        rec["t"] = round(time.time(), 3)
        self._bump("requests")
        if self.log_request is not None:
            try:
                self.log_request(rec)
            except Exception:  # noqa: BLE001 - a broken logger must not fail a request
                pass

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
            t0 = time.time()
            resp = up.complete(body)
            total_ms = round((time.time() - t0) * 1000.0, 1)

            cache = {"hit": restored, "slot": slot}
            if restored:
                self._bump("cache_hits")
            timings = resp.get("timings") or {}
            if store is not None and key is not None and not restored:
                self._save_slot(up, store, key, doc_id, slot, timings, cache)
            if text is not None:
                self._slot_prompt[up.name][slot] = text
            resp["engine_cache"] = cache
            resp["engine_node"] = up.name
            rec = {"node": up.name, "slot": slot, "stream": 0, "doc": bool(doc_id),
                   "cache": cache_state(cache), "total_ms": total_ms, "aborted": 0}
            rec.update(timing_fields(timings))
            self._record(rec)
            return resp
        finally:
            self._pools[up.name].release(slot)
            up.pending -= 1
            if not short:
                up.long_pending -= 1

    # -- streaming --------------------------------------------------------
    def stream_completion(self, payload: Dict[str, Any], doc_id: Optional[str] = None,
                          on_upstream: Optional[Callable[[Any], None]] = None
                          ) -> Iterator[bytes]:
        """Forward one streamed completion, line by line, releasing the slot at the end.

        Bytes go out exactly as llama-server wrote them: the router parses the `data:`
        frames only to account for the request. `on_upstream` receives the open
        `UpstreamStream` so the caller can abort it when the client disappears -- closing
        our side of the connection does not stop a prefill that is still running.
        """
        text = payload.get("prompt") if isinstance(payload.get("prompt"), str) else None
        short = text is not None and len(text) <= self.short_chars
        up = self.pick(doc_id, short=short)
        store = self.stores.get(up.name) if doc_id else None
        key = store.key(self.fingerprint, doc_id) if store and doc_id else None
        up.pending += 1
        if not short:
            up.long_pending += 1
        slot = up.slot
        started = time.time()
        ttft_ms: Optional[float] = None
        final: Dict[str, Any] = {}
        cache: Dict[str, Any] = {"hit": False, "slot": slot}
        restored = False
        client_gone = False
        stream = None
        self._bump("streams")
        try:
            slot = self._pools[up.name].acquire(prefer=self.prefer_slot(up, text), short=short)
            cache["slot"] = slot
            if store is not None and key is not None and store.lookup(key, self.fingerprint):
                try:
                    up.restore_slot(store.filename(key), slot)
                    restored = True
                    store.touch(key)
                    self._bump("cache_hits")
                except Exception:  # noqa: BLE001 - a broken cache file is a miss
                    store.forget(key)
            cache["hit"] = restored
            body = dict(payload)
            body["cache_prompt"] = True
            body["id_slot"] = slot
            body["stream"] = True
            with up.open_stream(body) as stream:
                if on_upstream is not None:
                    on_upstream(stream)
                for raw in stream:
                    if ttft_ms is None and raw.strip().startswith(b"data:"):
                        ttft_ms = round((time.time() - started) * 1000.0, 1)
                    obj = sse_payload(raw)
                    if obj is not None and ("timings" in obj or obj.get("stop")):
                        final = obj
                    yield raw
            if not stream.aborted:
                if text is not None:
                    self._slot_prompt[up.name][slot] = text
                if store is not None and key is not None and not restored:
                    self._save_slot(up, store, key, doc_id, slot, final.get("timings") or {},
                                    cache)
        except GeneratorExit:
            client_gone = True        # the caller stopped reading: that is a cancel
            raise
        except Exception:
            # An abort unblocks the read on purpose, so whatever it raised is not a fault.
            if stream is None or not stream.aborted:
                raise
        finally:
            if stream is not None and stream.aborted:
                client_gone = True
            self._pools[up.name].release(slot)
            up.pending -= 1
            if not short:
                up.long_pending -= 1
            if client_gone:
                self._bump("aborted")
            rec = {"node": up.name, "slot": slot, "stream": 1, "doc": bool(doc_id),
                   "cache": cache_state(cache), "ttft_ms": ttft_ms,
                   "total_ms": round((time.time() - started) * 1000.0, 1),
                   "aborted": 1 if client_gone else 0}
            rec.update(timing_fields(final.get("timings") or {}))
            self._record(rec)

    # -- cache ------------------------------------------------------------
    def _save_slot(self, up: Upstream, store: KvDiskStore, key: str, doc_id: str, slot: int,
                   timings: Dict[str, Any], cache: Dict[str, Any]) -> None:
        """Save the slot after a completed request, refusing when the node cannot reclaim."""
        n = int(timings.get("prompt_n") or 0) + int(timings.get("predicted_n") or 0)
        if n <= 0:
            cache["saved"] = False
            cache["save_refused"] = "no timings for this response, cannot size the slot"
            self._bump("cache_refused")
            return
        ok, why = store.can_accept(n)
        if not ok:
            # A remote node cannot free a file, so a save beyond its budget would leak
            # forever. Refusing is the only honest option (ADR-0022 appendix).
            cache["saved"] = False
            cache["save_refused"] = why
            self._bump("cache_refused")
            return
        t0 = time.time()
        try:
            up.save_slot(store.filename(key), slot)
            store.remember(key, store.filename(key), doc_id, self.fingerprint,
                           n_tokens=n, slot=slot)
            cache["saved"] = True
            cache["evicted"] = store.evict()
            self._bump("cache_saved")
        except Exception as exc:  # noqa: BLE001 - saving is best effort
            cache["saved"] = False
            cache["save_error"] = str(exc)
        cache["save_ms"] = round((time.time() - t0) * 1000.0, 1)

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
            "counters": dict(self._counters),
        }


