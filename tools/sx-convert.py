#!/usr/bin/env python3
"""Convert a HuggingFace Qwen-style model directory to a .sx file.

Weights are quantized to INT8 symmetric per-output-channel. Norms stay FP32.
No runtime conversion is performed by the engine.
"""
import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

MAGIC = 0x31485853
VERSION = 1
HEADER_SIZE = 256
TENSOR_SIZE = 128
MAX_NAME = 48
MAX_RANK = 4
DTYPE_INT8 = 1
DTYPE_F32 = 4
QUANT_INT8_PER_CHANNEL = 1


def align(v, a=64):
    return (v + a - 1) // a * a


def tensor_entry(name, dtype, dims, data_off, data_size, scale_off, scale_count, crc):
    name_b = name.encode()
    if len(name_b) >= MAX_NAME:
        raise ValueError(f"tensor name too long: {name}")
    rank = len(dims)
    if rank > MAX_RANK:
        raise ValueError(f"tensor rank too high: {name}")
    dims_padded = list(dims) + [0] * (MAX_RANK - rank)
    return struct.pack(
        "<48sII4QQQQIIII",
        name_b.ljust(MAX_NAME, b"\0"), dtype, rank, *dims_padded,
        data_off, data_size, scale_off, scale_count, 0, crc, 0,
    )


def quantize_int8(w):
    # w: [out, in] float32
    out = w.shape[0]
    flat = w.reshape(out, -1)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.rint(flat / scales[:, None]).clip(-127, 127).astype(np.int8)
    return q.reshape(w.shape), scales.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("output")
    ap.add_argument("--limit-tensors", type=int, default=0, help="debug: only first N tensors")
    ap.add_argument("--gptq-dir", default="", help="directory with layerN.safetensors GPTQ shards")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise SystemExit(f"missing {index_path}")
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]

    names = sorted(weight_map)
    if args.limit_tensors:
        names = names[: args.limit_tensors]

    records = []
    blobs = []
    for i, name in enumerate(names):
        arr = None
        if args.gptq_dir and name.startswith("model.layers."):
            parts = name.split(".")
            L = int(parts[2])
            key = ".".join(parts[3:])
            gp = Path(args.gptq_dir) / ("layer%d.safetensors" % L)
            if gp.exists():
                shard_t = load_file(str(gp))
                if key in shard_t:
                    arr = shard_t[key].float().numpy()
                elif key.endswith(".weight") and key[:-7] in shard_t:
                    arr = shard_t[key[:-7]].float().numpy()
        if arr is None:
            shard = model_dir / weight_map[name]
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                t = f.get_tensor(name)
            arr = t.float().numpy()
        if arr.ndim == 2 and "norm" not in name and "layernorm" not in name:
            q, scales = quantize_int8(arr)
            records.append({
                "name": name, "dtype": DTYPE_INT8, "dims": list(q.shape),
                "data": q.tobytes(), "scale": scales.tobytes(), "scale_count": len(scales),
            })
        else:
            records.append({
                "name": name, "dtype": DTYPE_F32, "dims": list(arr.shape),
                "data": arr.astype(np.float32).tobytes(), "scale": b"", "scale_count": 0,
            })
        if (i + 1) % 20 == 0 or i + 1 == len(names):
            print(f"read {i+1}/{len(names)}: {name}", flush=True)

    # Layout: header, tensor table, weights (4096-aligned), GPU, NPU, tokenizer.
    table_off = HEADER_SIZE
    table_size = len(records) * TENSOR_SIZE
    weights_off = align(table_off + table_size, 4096)

    entries = []
    cursor = weights_off
    for rec in records:
        data = rec["data"]
        scale = rec["scale"]
        data_off = align(cursor, 64)
        cursor = data_off + len(data)
        scale_off = align(cursor, 64)
        cursor = scale_off + len(scale)
        rec["data_offset"] = data_off
        rec["scale_offset"] = scale_off
        blobs.append((data_off, data))
        if scale:
            blobs.append((scale_off, scale))
        entries.append(tensor_entry(
            rec["name"], rec["dtype"], rec["dims"],
            data_off, len(data), scale_off if scale else 0, rec["scale_count"],
            zlib.crc32(data) & 0xFFFFFFFF,
        ))

    weights_end = cursor
    gpu_off = align(weights_end)
    npu_off = align(gpu_off)
    tok_path = model_dir / "tokenizer.json"
    tok = tok_path.read_bytes() if tok_path.exists() else b""
    tok_off = align(npu_off)
    total = tok_off + len(tok)

    header = struct.pack(
        "<IIIIIIII64sQQQQQQQQQQ10Q",
        MAGIC, VERSION, HEADER_SIZE, 1, 0, QUANT_INT8_PER_CHANNEL, len(entries), 0,
        model_dir.name.encode()[:63].ljust(64, b"\0"),
        table_off, table_size,
        weights_off, weights_end - weights_off,
        gpu_off, 0,
        npu_off, 0,
        tok_off, len(tok),
        *([0] * 10),
    )
    assert len(header) == HEADER_SIZE

    out = Path(args.output)
    with out.open("wb") as f:
        f.write(header)
        f.seek(table_off)
        f.write(b"".join(entries))
        for off, blob in blobs:
            f.seek(off)
            f.write(blob)
        if tok:
            f.seek(tok_off)
            f.write(tok)
        f.truncate(total)
    print(f"wrote {out} ({total} bytes, {len(entries)} tensors)")


if __name__ == "__main__":
    main()
