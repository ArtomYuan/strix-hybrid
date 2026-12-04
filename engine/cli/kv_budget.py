"""kv-budget: per-layer KV accounting for a context sweep (E2/KV axis).

    python3 -m engine.cli.kv_budget --gguf model.gguf --ctx 8192,32768,131072,262144
    python3 -m engine.cli.kv_budget --meta meta.json --ctx 262144 --vram 120
    python3 -m engine.cli.kv_budget --gguf m.gguf --ctx 262144 --vram 118 \
            --indexer-bytes 512 --fixed-mib 112.57 --md kv.md --json kv.json
    python3 -m engine.cli.kv_budget --gguf m.gguf --ctx 262144 \
            --ctk q8_0 --ctv q8_0 --indexer-elements 256 --md kv-q8.md

Two inputs are accepted because the model file usually lives on the lab box
while the numbers are wanted on a workstation:

  --gguf PATH   read GGUF metadata directly (engine.loader.gguf, metadata only);
  --meta PATH   a JSON object of GGUF key -> value, e.g. saved from that box.

`--vram` is the budget available to KV on the compute device, in GiB; `--ram`
is the host-memory budget for the spill case. Both are budgets for KV alone,
not for the whole model. Nothing here reads tensor payloads.
"""
from __future__ import annotations

import argparse
import json
import sys

from engine.core.placement import kv
from engine.loader import gguf

GiB = 1 << 30
MIB = 1 << 20


def _parse_ctx(text: str):
    out = []
    for part in text.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise SystemExit("--ctx needs at least one value")
    return out


def _load_meta(args):
    if args.gguf:
        f = gguf.scan(args.gguf)
        return f.kv, args.gguf
    if args.meta:
        with open(args.meta, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        if not isinstance(obj, dict):
            raise SystemExit("--meta must contain a JSON object")
        return obj, args.meta
    raise SystemExit("give --gguf or --meta")


def _md(rows, spec, source, args) -> str:
    lines = [
        "# KV budget",
        "",
        "- source: `%s`" % source,
        "- layers: %d total, **%d full-attention**, %d without per-token KV"
        % (spec.n_layer, spec.n_full_attention_layers,
           spec.n_layer - spec.n_full_attention_layers),
        "- cache types: K (%s), V (%s)"
        % (spec.k_type, spec.v_type),
        "- per full-attention layer, per token: %d B (K %d B + V %d B + indexer %d B)"
        % (spec.per_full_layer_token(), spec.k_row_bytes(), spec.v_row_bytes(),
           spec.indexer_bytes_per_layer_token),
        "- **per token: %d B (%.2f KiB)**; scalar formula (every layer K+V only) would say %d B (%.2f KiB)"
        % (kv.kv_bytes_per_token(spec), kv.kv_bytes_per_token(spec) / 1024.0,
           kv.scalar_bytes_per_token(spec), kv.scalar_bytes_per_token(spec) / 1024.0),
        "- context-fixed part (recurrent state, supplied by caller): %d B (%.2f MiB)"
        % (spec.fixed_bytes, spec.fixed_bytes / MIB),
        "",
        "| ctx | KV total | GiB | device | host | verdict |",
        "|--:|--:|--:|--:|--:|:--|",
    ]
    for r in rows:
        verdict = "fits device" if r.ram_bytes == 0 else (
            "spill to host" if r.fits else "does not fit")
        lines.append("| %d | %d | %.3f | %d | %d | %s |"
                     % (r.ctx, r.total, r.total / GiB, r.vram_bytes, r.ram_bytes, verdict))
    if spec.notes:
        lines += ["", "Notes:", ""] + ["- %s" % n for n in spec.notes]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="KV bytes per token and per context")
    ap.add_argument("--gguf", help="model file to read metadata from")
    ap.add_argument("--meta", help="JSON object of GGUF key -> value")
    ap.add_argument("--ctx", default="8192,32768,131072,262144",
                    help="comma-separated context sizes (default 8192,32768,131072,262144)")
    ap.add_argument("--vram", type=float, default=None,
                    help="KV budget on the compute device, GiB (omit to skip placement)")
    ap.add_argument("--ram", type=float, default=None,
                    help="host-memory budget for the spill case, GiB")
    ap.add_argument("--ctk", default="f16", choices=sorted(kv.CACHE_TYPES),
                    help="KV cache type for K (default f16); llama.cpp -ctk")
    ap.add_argument("--ctv", default="f16", choices=sorted(kv.CACHE_TYPES),
                    help="KV cache type for V (default f16); a quantised V needs "
                         "flash attention in llama.cpp")
    ap.add_argument("--dtype", default=None, choices=sorted(kv.CACHE_TYPES),
                    help="old single-type switch: sets both K and V, ignored when "
                         "--ctk/--ctv are given explicitly")
    ap.add_argument("--indexer-bytes", type=int, default=None,
                    help="measured indexer bytes per full-attention layer per token")
    ap.add_argument("--indexer-elements", type=int, default=None,
                    help="indexer elements per full-attention layer per token "
                         "(256 on the lab checkpoint: 512 B at f16, 272 B at q8_0)")
    ap.add_argument("--fixed-mib", type=float, default=0.0,
                    help="context-fixed bytes (recurrent state) in MiB, from the loader")
    ap.add_argument("--json", help="write the sweep as JSON")
    ap.add_argument("--md", help="write a markdown table")
    args = ap.parse_args(argv)

    meta, source = _load_meta(args)
    spec = kv.spec_from_metadata(meta,
                                 indexer_bytes_per_layer_token=args.indexer_bytes,
                                 dtype=args.dtype,
                                 k_type=args.ctk,
                                 v_type=args.ctv,
                                 indexer_elements_per_layer_token=args.indexer_elements,
                                 fixed_bytes=int(args.fixed_mib * MIB))
    ctxs = _parse_ctx(args.ctx)

    vram = int(args.vram * GiB) if args.vram is not None else (1 << 62)
    ram = int(args.ram * GiB) if args.ram is not None else None
    rows = kv.table(spec, ctxs, vram, ram)

    print("%-10s %14s %10s %14s %14s  %s"
          % ("ctx", "KV total B", "GiB", "device B", "host B", "verdict"))
    for r in rows:
        verdict = "fits" if r.ram_bytes == 0 else ("spill" if r.fits else "no-fit")
        print("%-10d %14d %10.3f %14d %14d  %s"
              % (r.ctx, r.total, r.total / GiB, r.vram_bytes, r.ram_bytes, verdict))
    print("per token: %d B (%.2f KiB); scalar formula: %d B (%.2f KiB)"
          % (kv.kv_bytes_per_token(spec), kv.kv_bytes_per_token(spec) / 1024.0,
             kv.scalar_bytes_per_token(spec), kv.scalar_bytes_per_token(spec) / 1024.0))
    for note in spec.notes:
        print("note: %s" % note)
    for r in rows:
        for w in r.warnings:
            print("warn ctx=%d: %s" % (r.ctx, w))

    if args.json:
        payload = {
            "source": source,
            "spec": {
                "n_layer": spec.n_layer,
                "n_full_attention_layers": spec.n_full_attention_layers,
                "n_head_kv": spec.n_head_kv,
                "head_dim_k": spec.head_dim_k,
                "head_dim_v": spec.head_dim_v,
                "k_type": spec.k_type,
                "v_type": spec.v_type,
                "indexer_bytes_per_layer_token": spec.indexer_bytes_per_layer_token,
                "fixed_bytes": spec.fixed_bytes,
                "notes": list(spec.notes),
            },
            "per_token_bytes": kv.kv_bytes_per_token(spec),
            "scalar_per_token_bytes": kv.scalar_bytes_per_token(spec),
            "rows": [r.as_dict() for r in rows],
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(_md(rows, spec, source, args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
