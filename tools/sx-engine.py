#!/usr/bin/env python3
"""PD-separated hybrid engine.

stdin:  {"id":"r1","hidden":"/path/layer0_in.bin","n":16}
stdout: {"id":"r1","status":"ok","first":...,"tokens":[...],"prefill_s":...,"decode_s":...}

Prefill worker: NPU prefill on B -> state -> final norm/lm_head on A's Arc.
Decode worker:  GPU decode on B from the imported state.

The two workers run concurrently, so a prefill for request N+1 overlaps the
decode of request N. Each request uses its own KV/state paths.
"""
import json
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid

B = "user@10.0.0.11"
SX = "~/source/strix-hybrid"
XCLBIN = "/tmp/wa512_4c_i8.xclbin"
INSTS = "/tmp/wa512_4c_i8.bin"
MODEL = "~/models/Qwen3-1.7B-gptq-xpu.sx"
GGUF = "~/models/Qwen3-1.7B-f16.gguf"
PY_A = "/home/user/xpu-venv/bin/python"
MAX_QUEUE = 8

prefill_q = queue.Queue(maxsize=MAX_QUEUE)
decode_q = queue.Queue(maxsize=MAX_QUEUE)

def sh(cmd):
    return subprocess.run(cmd, shell=True, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout

def prefill_worker():
    while True:
        item = prefill_q.get()
        if item is None:
            prefill_q.task_done(); return
        rid, hidden, n, first_row, pos0 = item
        print(f"[prefill] start {rid}", flush=True)
        t0 = time.time()
        tag = uuid.uuid4().hex[:8]
        kv_remote = f"/tmp/engine_{tag}_kv"
        hidden_remote = f"/tmp/engine_{tag}_hidden.bin"
        state_remote = f"/tmp/engine_{tag}_state.bin"
        state_local = f"/tmp/engine_{tag}_state.bin"
        layer_local = f"/tmp/engine_{tag}_layer27.bin"
        try:
            sh(f"scp -q {hidden} {B}:{hidden_remote}")
            sh(f"ssh -n {B} 'rm -rf {kv_remote} && mkdir -p {kv_remote} && cd {SX} && "
               f"LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/opt/rocm/lib SX_ALL=1 "
               f"SX_PACK_CACHE=/tmp/sx_pack_old SX_KV_DIR={kv_remote} "
               f"./sx-npu-all {MODEL} {XCLBIN} {INSTS} 0 {hidden_remote} >/dev/null'")
            sh(f"ssh -n {B} 'cd {SX} && python3 tools/skv-to-state.py {kv_remote} {state_remote} {pos0 if pos0 < 512 else 512} >/dev/null'")
            sh(f"scp -q {B}:/tmp/layer27_out.bin {layer_local}")
            out = sh(f"{PY_A} {SX}/tools/first-token.py /home/user/models/Qwen3-1.7B {layer_local} {first_row}")
            first = int(re.search(r"first_token\s+(\d+)", out).group(1))
            sh(f"scp -q {B}:{state_remote} {state_local}")
            prefill_s = round(time.time() - t0, 2)
            print(f"[prefill] done {rid} {prefill_s}s", flush=True)
            decode_q.put((rid, n, first, state_local, tag, prefill_s, pos0))
        except Exception as e:
            print(json.dumps({"id": rid, "status": "error", "stage": "prefill", "error": str(e)}), flush=True)
        finally:
            prefill_q.task_done()

def decode_worker():
    while True:
        item = decode_q.get()
        if item is None:
            decode_q.task_done(); return
        rid, n, first, state_local, tag, prefill_s, pos0 = item
        print(f"[decode] start {rid}", flush=True)
        t0 = time.time()
        remote_state = f"/tmp/engine_{tag}_state.bin"
        try:
            sh(f"scp -q {state_local} {B}:{remote_state}")
            dec = sh(f"ssh -n {B} 'cd ~/source/strix.cpp && LD_LIBRARY_PATH=/opt/rocm/lib "
                     f"/tmp/state-decode {GGUF} {remote_state} {first} {n} {pos0}'")
            toks = [int(x.split()[1]) for x in dec.strip().splitlines() if x.strip() and x.split()[0].isdigit()]
            print(json.dumps({"id": rid, "status": "ok", "first": first, "tokens": toks,
                              "prefill_s": prefill_s,
                              "decode_s": round(time.time() - t0, 2)}), flush=True)
        except Exception as e:
            print(json.dumps({"id": rid, "status": "error", "stage": "decode", "error": str(e)}), flush=True)
        finally:
            decode_q.task_done()

def main():
    tp = threading.Thread(target=prefill_worker, daemon=True)
    td = threading.Thread(target=decode_worker, daemon=True)
    tp.start(); td.start()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = {}
        try:
            req = json.loads(line)
            rid = req.get("id", str(int(time.time()*1000)))
            hidden = req.get("hidden")
            if not hidden:
                hidden = f"/tmp/engine_prompt_{rid}.bin"
                ph = sh(f"{PY_A} {SX}/tools/prompt-hidden.py /home/user/models/Qwen3-1.7B "
                        f"{shlex.quote(req['prompt'])} {hidden} 512")
                real_len = int(re.search(r"real_len\s+(\d+)", ph).group(1))
                first_row = real_len - 1
                pos0 = real_len
            else:
                first_row = int(req.get("first_row", -1))
                pos0 = int(req.get("pos0", 512))
            prefill_q.put_nowait((rid, hidden, int(req.get("n", 16)), first_row, pos0))
        except queue.Full:
            print(json.dumps({"id": req.get("id"), "status": "busy", "error": "prefill queue full"}), flush=True)
        except Exception as e:
            print(json.dumps({"id": None, "status": "error", "error": str(e)}), flush=True)

    prefill_q.put(None)
    prefill_q.join()
    decode_q.put(None)
    decode_q.join()

if __name__ == "__main__":
    main()
