"""KV-cache accounting: per-layer bytes per token, then bytes per context.

Why this module exists: a scalar formula (`n_layer x 2 x n_head_kv x head_dim x
dtype`) is only right for a model whose every layer is full attention. On a
hybrid-attention checkpoint most layers carry no KV at all (they keep a fixed
recurrent state instead), and some full-attention layers carry a second,
K-only cache for the sparse indexer. Computing KV that way on
`Qwen3.8-Flash-Next` (48 layers, `full_attention_interval=4`) overestimates by
3.17x: 96 KiB/token instead of 30.25 KiB/token.

So the unit here is a layer, not a model:

  * `n_full_attention_layers` layers keep K and V for every token;
  * `indexer_bytes_per_layer_token` extra bytes per full-attention layer, K-only;
  * every other layer keeps a recurrent state whose size does not grow with
    context — that is `fixed_bytes`, passed in by the caller because its layout
    is a loader concern, not arithmetic.

Everything is integer bytes. No rounding, no "approximately": the placement
planner's accounting rule (`sum(assigned) == sum(expected)`) applies here too.
Stdlib only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

GiB = 1 << 30

# dtype name -> bytes per element. Only the element sizes matter here; the
# container (block-quantised K/V) is a loader detail and is not modelled.
DTYPE_BYTES = {"f32": 4, "f16": 2, "bf16": 2, "q8_0": 1, "q4_0": 1}


@dataclass(frozen=True)
class KvSpec:
    """Layer layout of one model's KV cache, plus the fixed per-context part."""

    n_layer: int
    n_full_attention_layers: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    dtype_bytes: int = 2
    indexer_bytes_per_layer_token: int = 0
    fixed_bytes: int = 0
    notes: Tuple[str, ...] = field(default=())

    def per_full_layer_token(self) -> int:
        kv = self.n_head_kv * (self.head_dim_k + self.head_dim_v) * self.dtype_bytes
        return kv + self.indexer_bytes_per_layer_token


def _as_int(value) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def spec_from_metadata(meta: Dict[str, object],
                       indexer_bytes_per_layer_token: Optional[int] = None,
                       dtype: str = "f16",
                       fixed_bytes: int = 0) -> KvSpec:
    """Build a KvSpec from GGUF metadata keys.

    `meta` is a plain dict of GGUF key -> value (e.g. `GGUFFile.kv`). Keys are
    looked up under the file's own `general.architecture` prefix, so the same
    code serves any hybrid-attention checkpoint that follows the convention.
    """
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError("metadata has no general.architecture")

    def get(name: str):
        return meta.get("%s.%s" % (arch, name))

    n_layer = _as_int(get("block_count"))
    n_head_kv = _as_int(get("attention.head_count_kv"))
    head_k = _as_int(get("attention.key_length"))
    head_v = _as_int(get("attention.value_length"))
    if n_layer is None or n_head_kv is None or head_k is None or head_v is None:
        raise ValueError(
            "%s: need block_count, attention.head_count_kv, attention.key_length, "
            "attention.value_length" % arch)

    interval = _as_int(get("full_attention_interval")) or 0
    notes = []
    if interval > 1:
        n_full = n_layer // interval
        if n_layer % interval:
            notes.append(
                "block_count %d is not a multiple of full_attention_interval %d; "
                "%d full-attention layers assumed (floor)" % (n_layer, interval, n_full))
    else:
        n_full = n_layer
        if interval == 0:
            notes.append(
                "no full_attention_interval in metadata: every layer treated as full "
                "attention, which is the scalar formula and overestimates hybrids")

    dtype_bytes = DTYPE_BYTES[dtype]
    idx = 0
    if _as_int(get("attention.indexer.head_count")) and _as_int(get("attention.indexer.key_length")):
        derived = (_as_int(get("attention.indexer.head_count"))
                   * _as_int(get("attention.indexer.key_length")) * dtype_bytes)
        if indexer_bytes_per_layer_token is None:
            idx = derived
            notes.append(
                "indexer bytes derived from head_count x key_length = %d B/layer/token; "
                "the lab checkpoint's loader reports 512 B (half of it) — pass the "
                "measured value when you have one" % derived)
        else:
            idx = int(indexer_bytes_per_layer_token)
            if idx != derived:
                notes.append(
                    "indexer bytes given as %d B/layer/token, derived would be %d B"
                    % (idx, derived))
    elif indexer_bytes_per_layer_token:
        idx = int(indexer_bytes_per_layer_token)

    return KvSpec(n_layer=n_layer, n_full_attention_layers=n_full,
                  n_head_kv=n_head_kv, head_dim_k=head_k, head_dim_v=head_v,
                  dtype_bytes=dtype_bytes, indexer_bytes_per_layer_token=idx,
                  fixed_bytes=int(fixed_bytes), notes=tuple(notes))


def kv_bytes_per_token(spec: KvSpec) -> int:
    """Per-layer accounting: only full-attention layers keep per-token KV."""
    return spec.n_full_attention_layers * spec.per_full_layer_token()


def scalar_bytes_per_token(spec: KvSpec) -> int:
    """The naive formula this module exists to replace.

    `n_layer x 2 x n_head_kv x head_dim x dtype_bytes`: every layer treated as
    full attention, and the indexer cache left out. That is the shape of the
    formula that produced "96 KiB/token" for a 48-layer hybrid checkpoint whose
    real KV is 30.25 KiB/token — it over-counts layers by 4x and drops 512 B per
    full-attention layer. Kept as a named function so the size of the error is a
    number, not an opinion.
    """
    kv = spec.n_head_kv * (spec.head_dim_k + spec.head_dim_v) * spec.dtype_bytes
    return spec.n_layer * kv


def kv_total(spec: KvSpec, ctx: int) -> int:
    """Bytes for one sequence of `ctx` tokens, including the context-fixed part."""
    if ctx < 0:
        raise ValueError("ctx must be >= 0")
    return kv_bytes_per_token(spec) * int(ctx) + spec.fixed_bytes


@dataclass
class KvPlan:
    ctx: int
    per_token: int
    total: int
    vram_bytes: int = 0
    ram_bytes: int = 0
    fits: bool = True
    warnings: list = field(default_factory=list)

    def accounting_exact(self) -> bool:
        return self.vram_bytes + self.ram_bytes == self.total

    def as_dict(self) -> Dict[str, object]:
        return {
            "ctx": self.ctx,
            "per_token_bytes": self.per_token,
            "per_token_KiB": round(self.per_token / 1024.0, 3),
            "total_bytes": self.total,
            "total_GiB": round(self.total / GiB, 3),
            "vram_bytes": self.vram_bytes,
            "ram_bytes": self.ram_bytes,
            "fits": self.fits,
            "accounting_exact": self.accounting_exact(),
            "warnings": list(self.warnings),
        }


def plan_kv(spec: KvSpec, ctx: int, vram_free: int, ram_free: Optional[int] = None) -> KvPlan:
    """Place one sequence's KV: device first, host memory on spill.

    No penalty factor is applied here — the measured cost of a host-side KV
    (5.8x slower decode on the lab box) is a measurement, not arithmetic, and it
    lives in the docs, not in this model.
    """
    total = kv_total(spec, ctx)
    plan = KvPlan(ctx=int(ctx), per_token=kv_bytes_per_token(spec), total=total)
    if total <= vram_free:
        plan.vram_bytes = total
        return plan
    plan.vram_bytes = max(0, int(vram_free))
    rest = total - plan.vram_bytes
    plan.ram_bytes = rest
    plan.warnings.append(
        "KV does not fit the device budget: %d B spill to host memory "
        "(llama.cpp -nkvo; measured decode cost on the lab box was 5.8x slower)"
        % rest)
    if ram_free is not None and rest > ram_free:
        plan.fits = False
        plan.warnings.append(
            "host memory short by %d B as well: this context does not fit" % (rest - ram_free))
    return plan


def table(spec: KvSpec, ctxs, vram_free: int, ram_free: Optional[int] = None):
    """Rows for a context sweep; every row is a KvPlan."""
    return [plan_kv(spec, c, vram_free, ram_free) for c in ctxs]
