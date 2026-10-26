#!/usr/bin/env python3
"""Persistent request orchestrator for the hybrid engine.

Input: one JSON object per line on stdin: {"hidden": "/path/layer0_in.bin", "n": 16}
Output: one JSON object per line on stdout with the first token and decoded tokens.

NPU prefill and GPU decode run on B; final norm + lm_head run on A's Arc XPU.
"""
import json
import re
import subprocess
import sys

B = "user@10.0.0.11"
SX = "~/source/strix-hybrid"
XCLBIN = "/tmp/wa512_4c_i8.xclbin"
INSTS = "/tmp/wa512_4c_i8.bin"
MODEL = "~/models/Qwen3-1.7B-gptq-xpu.sx"
GGUF = "~/models/Qwen3-1.7B-f16.gguf"
PY_A = "/home/user/xpu-venv/bin/python"

def sh(cmd):
    return subprocess.run(cmd, shell=True, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout

def run(hidden, n):
    sh(f"ssh -n {B} 'rm -rf /tmp/engine_kv && mkdir -p /tmp/engine_kv && cd {SX} && "
       f"LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/opt/rocm/lib SX_ALL=1 "
       f"SX_PACK_CACHE=/tmp/sx_pack_old SX_KV_DIR=/tmp/engine_kv "
       f"./sx-npu-all {MODEL} {XCLBIN} {INSTS} 0 {hidden} >/dev/null'")
    sh(f"ssh -n {B} 'cd {SX} && python3 tools/skv-to-state.py /tmp/engine_kv /tmp/engine_state.bin >/dev/null'")
    sh(f"scp -q {B}:/tmp/layer27_out.bin /tmp/engine_layer27.bin")
    out = sh(f"{PY_A} {SX}/tools/first-token.py /home/user/models/Qwen3-1.7B /tmp/engine_layer27.bin -1")
    first = int(re.search(r"first_token\s+(\d+)", out).group(1))
    sh(f"scp -q {B}:/tmp/engine_state.bin /tmp/engine_state.bin")
    dec = sh(f"ssh -n {B} 'cd ~/source/strix.cpp && LD_LIBRARY_PATH=/opt/rocm/lib "
             f"/tmp/state-decode {GGUF} /tmp/engine_state.bin {first} {n}'")
    toks = [int(x.split()[1]) for x in dec.strip().splitlines() if x.strip() and x.split()[0].isdigit()]
    return {"first": first, "tokens": toks}

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = run(req["hidden"], int(req.get("n", 16)))
        print(json.dumps(resp), flush=True)

if __name__ == "__main__":
    main()
