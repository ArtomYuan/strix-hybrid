"""What run config to use for a given context — from S2's measurements, not from taste.

S2 (2026-12-07, IQ4_XS / qwen4exp A3B, one gfx1151) swept batch, load mode and FA at
7,300 and 117,914 tokens. Three results are load-bearing here:

* **Batch is not the lever.** `-b 512` vs `-b 2048` moved prefill by -1.4% at 8k and
  +1.5% at 128k; `-ub 2048` was -2.8% at 8k and **aborted with ROCm OOM** at 128k.
* **`-lm none` buys nothing and does not fit.** -2.3% at 8k, **OOM** at 128k (87 GiB of
  weights all resident plus the KV).
* **FA is the only large number, and it changes the output.** `-fa on` is +4.5% at 8k and
  +43.6% at 128k, but the greedy ids diverge from token 10 of 64 on the same prompt
  (ADR-0020's lesson, measured again).

So the safe profile is the plain one; FA is available but must be asked for explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# bench pp t/s, llama-bench -p <tokens> -n 0 -r 1, 2026-12-07, evidence e3/s-line/s2/
PROFILE_NAME = "qwen3.8-flash-next-iq4_xs"
MAX_CTX = 262_144
MEASURED_CTX = (7_300, 117_914)

# (batch, ubatch, fa, load_mode) -> prefill tokens/s at each measured context
TABLE: Dict[Tuple[int, int, str, str], Dict[int, float]] = {
    (2048, 512, "off", "mmap"): {7_300: 585.2, 117_914: 220.3},
    (512, 512, "off", "mmap"): {7_300: 577.1, 117_914: 223.5},
    (2048, 2048, "off", "mmap"): {7_300: 569.0},
    (2048, 512, "off", "none"): {7_300: 571.6},
    (2048, 512, "on", "mmap"): {7_300: 611.8, 117_914: 316.4},
}

# combinations that aborted at a measured context, with the context it died at
REFUSALS: List[Tuple[str, int, str]] = [
    ("ubatch=2048", 117_914, "ROCm OOM in graph_compute (S2 a2, 2026-12-07)"),
    ("load_mode=none", 117_914, "ROCm OOM: weights all resident + KV (S2 a3, 2026-12-07)"),
]


@dataclass(frozen=True)
class RunConfig:
    batch: int = 2048
    ubatch: int = 512
    fa: str = "off"
    load_mode: str = "mmap"

    def flags(self) -> List[str]:
        return ["-b", str(self.batch), "-ub", str(self.ubatch),
                "-fa", self.fa, "-lm", self.load_mode]

    def key(self) -> Tuple[int, int, str, str]:
        return (self.batch, self.ubatch, self.fa, self.load_mode)

    def changes_output(self) -> bool:
        return self.fa == "on"


SAFE = RunConfig()


def problems(cfg: RunConfig, ctx: int) -> List[str]:
    """Why this config must not be used at this context (empty list = fine)."""
    out: List[str] = []
    if ctx > MAX_CTX:
        out.append("ctx %d exceeds the model's %d" % (ctx, MAX_CTX))
    for rule, at_ctx, why in REFUSALS:
        name, value = rule.split("=", 1)
        actual = {"ubatch": str(cfg.ubatch), "load_mode": cfg.load_mode}.get(name)
        if actual == value and ctx >= at_ctx:
            out.append("%s at ctx>=%d: %s" % (rule, at_ctx, why))
    return out


def recommend(ctx: int, allow_output_change: bool = False) -> RunConfig:
    """The fastest config measured at or below `ctx` that is known to fit and (by default)
    to leave the sampled ids alone."""
    if allow_output_change:
        fast = RunConfig(fa="on")
        if not problems(fast, ctx):
            return fast
    return SAFE


def expected_pp(cfg: RunConfig, ctx: int) -> Optional[float]:
    """Measured prefill t/s at the nearest measured context, or None if unmeasured."""
    row = TABLE.get(cfg.key())
    if not row:
        return None
    nearest = min(row, key=lambda c: abs(c - ctx))
    return row[nearest]


def expected_pp_exact(cfg: RunConfig, ctx: int) -> Optional[float]:
    return TABLE.get(cfg.key(), {}).get(ctx)
