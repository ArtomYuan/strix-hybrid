#!/usr/bin/env python3
"""Persistent request queue for the hybrid engine.

stdin:  one JSON request per line:
        {"id": "r1", "hidden": "/path/layer0_in.bin", "n": 16}
stdout: one JSON result per line, with status/error.

NPU prefill and GPU decode run on B; final norm + lm_head run on A's Arc XPU.
Only one request is executed at a time (the NPU and GPU are shared), so the
queue is a FIFO with bounded backpressure rather than parallel execution.
"""
import json
import queue
import re
import subprocess
import sys
import threading
import time

B = "user@10.0.0.11"
SX = "~/source/strix-hybrid"
XCLBIN = "/tmp/wa512_4c_i8.xclbin"
INSTS = "/tmp/wa512_4c_i8.bin"
MODEL = "~/models/Qwen3-1.7B-gptq-xpu.sx"
GGUF = "~/models/Qwen3-1.7B-f16.gguf"
PY_A = "/home/user/xpu-venv/bin/python"
MAX_QUEUE = 4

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
    sh(f"scp -q /tmp/engine_state.bin {B}:/tmp/engine_state.bin")
    dec = sh(f"ssh -n {B} 'cd ~/source/strix.cpp && LD_LIBRARY_PATH=/opt/rocm/lib "
             f"/tmp/state-decode {GGUF} /tmp/engine_state.bin {first} {n}'")
    toks = [int(x.split()[1]) for x in dec.strip().splitlines() if x.strip() and x.split()[0].isdigit()]
    return first, toks

def worker(q):
    while True:
        item = q.get()
        if item is None:
            q.task_done()
            return
        rid, hidden, n = item
        t0 = time.time()
        try:
            first, toks = run(hidden, n)
            print(json.dumps({"id": rid, "status": "ok", "first": first,
                              "tokens": toks, "elapsed_s": round(time.time()-t0, 2)}), flush=True)
        except Exception as e:
            print(json.dumps({"id": rid, "status": "error", "error": str(e)}), flush=True)
        finally:
            q.task_done()

def main():
    q = queue.Queue(maxsize=MAX_QUEUE)
    th = threading.Thread(target=worker, args=(q,), daemon=True)
    th.start()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = {}
        try:
            req = json.loads(line)
            rid = req.get("id", str(int(time.time()*1000)))
            item = (rid, req["hidden"], int(req.get("n", 16)))
            q.put_nowait(item)
        except queue.Full:
            print(json.dumps({"id": req.get("id"), "status": "busy",
                              "error": "queue full"}), flush=True)
        except Exception as e:
            print(json.dumps({"id": None, "status": "error", "error": str(e)}), flush=True)
    q.put(None)
    q.join()

if __name__ == "__main__":
    main()
