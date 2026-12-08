"""One llama-server backend: health, completion, and slot save/restore.

Kept deliberately dumb: it forwards bytes and reports what happened. All policy
(stickiness, cache decisions, ordering) lives in `router`.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class UpstreamError(RuntimeError):
    """The backend answered, but not with what the API promises."""


@dataclass
class Upstream:
    name: str
    base_url: str
    save_dir: Optional[str] = None      # llama-server --slot-save-path on that node
    local: bool = False                 # can this process see/delete files in save_dir?
    slot: int = 0                       # default slot when the caller does not name one
    slots: int = 1                      # how many slots this backend was started with (-np)
    plan: Optional[Dict[str, Any]] = None  # the plan it was started from, if the config gave one
    health_timeout_s: float = 3.0
    call_timeout_s: float = 1800.0
    pending: int = 0
    long_pending: int = 0
    fingerprint: Dict[str, Any] = field(default_factory=dict)

    # -- plumbing ---------------------------------------------------------
    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def _call(self, path: str, payload: Optional[dict] = None, timeout: Optional[float] = None,
              method: Optional[str] = None) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self._url(path), data=data,
                                     method=method or ("POST" if data is not None else "GET"))
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=timeout or self.call_timeout_s) as resp:
            body = resp.read().decode("utf-8", "replace")
            return json.loads(body) if body.strip() else {}

    # -- endpoints --------------------------------------------------------
    def health(self) -> bool:
        try:
            self._call("/health", timeout=self.health_timeout_s)
            return True
        except Exception:  # noqa: BLE001 - any failure means "not usable now"
            return False

    def props(self) -> Dict[str, Any]:
        try:
            out = self._call("/props", timeout=self.health_timeout_s * 2)
            return out if isinstance(out, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def complete(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        out = self._call("/completion", payload)
        if not isinstance(out, dict):
            raise UpstreamError("%s: /completion did not return an object" % self.name)
        return out

    def save_slot(self, filename: str, slot: Optional[int] = None) -> Dict[str, Any]:
        return self._slot("save", filename, slot)

    def restore_slot(self, filename: str, slot: Optional[int] = None) -> Dict[str, Any]:
        return self._slot("restore", filename, slot)

    def slot_state(self) -> List[Dict[str, Any]]:
        """GET /slots — what each slot is doing. The build we run returns id/is_processing/
        n_ctx/speculative and no token list, so prefix matching cannot come from here."""
        out = self._call("/slots", timeout=self.health_timeout_s * 2)
        if isinstance(out, dict):
            out = out.get("slots") or []
        return out if isinstance(out, list) else []

    def _slot(self, action: str, filename: str, slot: Optional[int] = None) -> Dict[str, Any]:
        idx = self.slot if slot is None else slot
        out = self._call("/slots/%d?action=%s" % (idx, action), {"filename": filename})
        if not isinstance(out, dict):
            raise UpstreamError("%s: slot %s returned %r" % (self.name, action, type(out).__name__))
        return out

