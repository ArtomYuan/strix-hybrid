#!/usr/bin/env python3
"""Build a llama.cpp sequence-state blob from 28 SKV1 files.

Format (host, f32 KV, no cell ext, no rotation):
  u32 io_magic, i32 seq_id
  u32 n_stream
  per stream: u32 cell_count, then per cell: i32 pos, u32 n_seq_id, i32 seq_id
  u32 v_trans, u32 n_layer, u32 n_rot_k, u32 n_rot_v
  per layer: i32 k_type, u64 row_size, K rows
  per layer: i32 v_type, u64 row_size, V rows
"""
import struct, sys
from pathlib import Path

MAGIC = 0xAF143CD8
LAYERS = 28
TOKENS = 512
KV_HEADS = 8
HEAD_DIM = 128
KV_EMBD = KV_HEADS * HEAD_DIM
F32 = 0

def read_kv(path):
    b = Path(path).read_bytes()
    if len(b) < 128:
        raise ValueError("short " + path)
    magic, ver, hsz, dtype, layer, tokens, heads, dim = struct.unpack_from("<8I", b, 0)
    if magic != 0x31564B53 or hsz != 128:
        raise ValueError("bad header " + path)
    k_off, v_off, k_bytes, v_bytes = struct.unpack_from("<4Q", b, 32)
    return b[k_off:k_off+k_bytes], b[v_off:v_off+v_bytes]

def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/kv3")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/skv_state.bin")
    tokens = int(sys.argv[3]) if len(sys.argv) > 3 else TOKENS
    ks, vs = [], []
    for i in range(LAYERS):
        k, v = read_kv(src / f"layer{i}.kv")
        if len(k) != TOKENS * KV_EMBD * 4 or len(v) != len(k):
            raise ValueError(f"layer{i} bad size")
        ks.append(k); vs.append(v)

    buf = bytearray()
    buf += struct.pack("<Ii", MAGIC, 0)       # seq_id 0
    buf += struct.pack("<I", 1)               # n_stream
    buf += struct.pack("<I", tokens)          # cell_count
    for pos in range(tokens):
        buf += struct.pack("<iIi", pos, 1, 0) # pos, n_seq_id, seq_id
    buf += struct.pack("<4I", 0, LAYERS, 0, 0)  # v_trans, n_layer, n_rot_k, n_rot_v
    for k in ks:
        buf += struct.pack("<iQ", F32, KV_EMBD * 4)
        buf += k[:tokens * KV_EMBD * 4]
    for v in vs:
        buf += struct.pack("<iQ", F32, KV_EMBD * 4)
        buf += v[:tokens * KV_EMBD * 4]
    out.write_bytes(buf)
    print("wrote", out, len(buf), "bytes")

if __name__ == "__main__":
    main()
