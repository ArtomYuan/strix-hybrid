#!/usr/bin/env python3
"""Create a small synthetic .sx file for loader tests."""
import struct
import sys
import zlib
from pathlib import Path

MAGIC = 0x31485853  # SXH1
VERSION = 1
HEADER_SIZE = 256
TENSOR_SIZE = 128
MAX_NAME = 48
MAX_RANK = 4


def align(v, a=64):
    return (v + a - 1) // a * a


def tensor_entry(name, dtype, dims, data_offset, data, scales=b"", crc=None):
    name_b = name.encode()
    assert len(name_b) < MAX_NAME
    name_b = name_b.ljust(MAX_NAME, b"\0")
    rank = len(dims)
    assert rank <= MAX_RANK
    dims_padded = list(dims) + [0] * (MAX_RANK - rank)
    scale_count = len(scales) // 2
    if crc is None:
        crc = zlib.crc32(data) & 0xFFFFFFFF
    return struct.pack(
        "<48sII4QQQQIIII",
        name_b, dtype, rank, *dims_padded,
        data_offset, len(data), 0, scale_count, 0, crc, 0,
    )


def main(out_path):
    # Two synthetic INT8 tensors.
    t0 = bytes(range(32))
    t1 = bytes((i * 7) & 0xFF for i in range(32))

    table_off = HEADER_SIZE
    table_size = 2 * TENSOR_SIZE
    weights_off = align(table_off + table_size, 4096)
    t0_off = weights_off
    t1_off = t0_off + len(t0)
    weights_end = t1_off + len(t1)
    gpu_off = align(weights_end)
    gpu = b"GPUARTIFACT00000"
    npu_off = align(gpu_off + len(gpu))
    npu = b"NPUARTIFACT00000"
    tok_off = align(npu_off + len(npu))
    tok = b"TOKENIZER"

    table = b"".join([
        tensor_entry("embed.weight", 1, [4, 8], t0_off, t0),
        tensor_entry("layer0.qkv.weight", 1, [8, 4], t1_off, t1),
    ])
    assert len(table) == table_size

    header = struct.pack(
        "<IIIIIIII64sQQQQQQQQQQ10Q",
        MAGIC, VERSION, HEADER_SIZE, 1, 0, 1, 2, 0,
        b"synthetic-test".ljust(64, b"\0"),
        table_off, table_size,
        weights_off, weights_end - weights_off,
        gpu_off, len(gpu),
        npu_off, len(npu),
        tok_off, len(tok),
        *([0] * 10),
    )
    assert len(header) == HEADER_SIZE

    buf = bytearray(tok_off + len(tok))
    buf[0:HEADER_SIZE] = header
    buf[table_off:table_off + table_size] = table
    buf[t0_off:t0_off + len(t0)] = t0
    buf[t1_off:t1_off + len(t1)] = t1
    buf[gpu_off:gpu_off + len(gpu)] = gpu
    buf[npu_off:npu_off + len(npu)] = npu
    buf[tok_off:tok_off + len(tok)] = tok

    Path(out_path).write_bytes(buf)
    print(f"wrote {out_path} ({len(buf)} bytes)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test.sx")
