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

# --- slots (S3) -------------------------------------------------------------
# Measured feasible on one box (host-a, 2026-12-07): 2 slots x 256K ran two concurrent
# requests with GTT peak 95.27 GB; 4 slots x 128K and 1 slot x 512K are the other two
# ways to spend the same ~30 GiB of KV headroom. 512K needs RoPE and changes the output.
@dataclass(frozen=True)
class SlotPlan:
    slots: int
    ctx_per_slot: int
    rope: bool = False
    fa: str = "off"

    def flags(self) -> List[str]:
        out = ["-np", str(self.slots), "--kv-unified-per-slot", str(self.ctx_per_slot)]
        if self.rope:
            out += ["-c", str(self.ctx_per_slot), "--rope-scale", "2",
                    "--yarn-orig-ctx", str(MAX_CTX)]
        if self.fa != "off":
            out += ["-fa", self.fa]
        return out

    def changes_output(self) -> bool:
        return self.rope or self.fa != "off"


# Pools are sized to the request, not to the model's ceiling: S4 measured that a 58,928-
# token prefill dies on both boxes when the slot pool is 262,144 (4x what it needs) and
# succeeds when `-c` matches the prompt. So the pool is `slots x ctx_per_slot`, one slot
# holds one request, and `slot_plan` only spends more slots when the caller asks for them.
#
# C (ADR-0027): four 256K slots fit only with FA on. Measured on host-a, 2026-12-08:
#   * f16 + `-fa off` did NOT start -- the KV pool allocated (GTT climbed to 111.88 GB)
#     and then the 13.5 GiB pp compute buffer failed: "cudaMalloc failed: out of memory".
#   * f16 + `-fa on` started, served four concurrent requests, GTT peak 98.96 GB.
#   * q8_0 + `-fa on` started too (86.05 GB) but is not offered: it costs 0.63x decode
#     (ADR-0026) and this tier already fits without it.
# The 4x256K tier therefore changes the sampled ids (FA), which is why it sits behind
# --allow-output-change.
#
# These are shapes that were run, not a grid: 2 x 64K and 2 x 128K were never measured, so
# they are not listed and a caller asking for 2 slots at 128K gets the measured 2 x 256K
# tier rather than a guessed one. The lowest tier is 64K, so a small request still gets a
# 65,536-token pool -- finer than that would need a new measurement.
SLOT_PLANS: List[SlotPlan] = [
    SlotPlan(1, 65_536),
    SlotPlan(1, 131_072),
    SlotPlan(1, 262_144),
    SlotPlan(1, 524_288, rope=True, fa="on"),
    SlotPlan(2, 262_144),
    SlotPlan(4, 65_536),
    SlotPlan(4, 131_072),
    SlotPlan(4, 262_144, fa="on"),
]

# 512K: refused while `-fa off` (S3 A4: SIGKILLed while allocating), accepted with
# `-fa on` (S4 C: came up, 2,186-token request served, GTT peak 81.65 GB). FA is what
# makes it fit -- it drops the attention buffer -- and it changes the sampled ids, so the
# plan stays behind --allow-output-change.
SLOT_REFUSALS: List[Tuple[SlotPlan, str]] = []


def _pool(p: SlotPlan) -> int:
    """Tokens of KV the plan allocates: what the box has to pay for."""
    return p.slots * p.ctx_per_slot


def _best_fitting(ctx: int, allow_output_change: bool,
                  slots: Optional[int]) -> Optional[SlotPlan]:
    limit = 1 if slots is None else slots
    fitting = [p for p in SLOT_PLANS if p.ctx_per_slot >= ctx and p.slots <= limit]
    if not fitting:
        return None
    keeping_ids = [p for p in fitting if allow_output_change or not p.changes_output()]
    return min(keeping_ids or fitting, key=lambda p: (-p.slots, _pool(p)))


def slot_plan(ctx: int, allow_output_change: bool = False,
              slots: Optional[int] = None) -> Optional[SlotPlan]:
    """The plan that holds `ctx` per request in the smallest measured pool.

    `slots` is how many slots the caller wants to run at once. Omit it and the pool is
    sized to the one request (`slots=1`), which is what ADR-0025 §3 asks for; a request of
    235,885 tokens therefore gets 1 x 256K (pool 262,144) and not 2 x 256K (524,288).
    Among the plans that hold `ctx` within `slots`, more slots wins, then the smaller
    pool. A plan that leaves the sampled ids alone is preferred; an output-changing one
    comes back only when nothing id-preserving fits (512K's RoPE, and 4 x 256K, which does
    not start without FA), and the caller is expected to refuse it unless it was asked for.
    """
    return _best_fitting(ctx, allow_output_change, slots)


def slot_refusal(ctx: int) -> Optional[str]:
    """Why a bigger plan does not exist -- only when `ctx` actually needed one."""
    feasible_max = max(p.ctx_per_slot for p in SLOT_PLANS)
    if ctx <= feasible_max:
        return None
    for p, why in SLOT_REFUSALS:
        if p.ctx_per_slot >= ctx:
            return "%d slots x %d: %s" % (p.slots, p.ctx_per_slot, why)
    return None

SAFE = RunConfig()


def problems(cfg: RunConfig, ctx: int, rope: bool = False) -> List[str]:
    """Why this config must not be used at this context (empty list = fine)."""
    out: List[str] = []
    if ctx > MAX_CTX and not rope:
        out.append("ctx %d exceeds the model's %d without RoPE" % (ctx, MAX_CTX))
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





