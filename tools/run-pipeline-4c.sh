#!/bin/bash
# NPU prefill pipeline. Defaults to the shipped M=1536/8c kernel; pass
# SX_XCLBIN/SX_INSTS for the frozen 4c baseline
# (bench/npu/xclbin/artifacts/wa512_4c_i8.*) or any other kernel.
set -e
cd "$HOME/source/strix-hybrid"
M="$HOME/models/Qwen3-1.7B-gptq-xpu.sx"
X=${SX_XCLBIN:-$HOME/source/strix-hybrid/bench/npu/xclbin/artifacts/wa1536_K512_N512_8c.xclbin}
I=${SX_INSTS:-$HOME/source/strix-hybrid/bench/npu/xclbin/artifacts/wa1536_K512_N512_8c.bin}
IN=/tmp/hf_golden/layer0_in.bin
KV=/tmp/kv_pipeline_4c
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/opt/rocm/lib
export SX_PACK_CACHE=/tmp/sx_pack_old
rm -rf "$KV"; mkdir -p "$KV"
t0=$(date +%s%N)
SX_ALL=1 SX_KV_DIR="$KV" ./sx-npu-all "$M" "$X" "$I" 0 "$IN" >/tmp/pipeline_4c_npu.log 2>&1
t1=$(date +%s%N)
python3 tools/skv-to-state.py "$KV" /tmp/skv_state_4c.bin >/dev/null
t2=$(date +%s%N)
/tmp/state-generate "$HOME/models/Qwen3-1.7B-f16.gguf" /tmp/skv_state_4c.bin /tmp/ids512.txt 16 > /tmp/pipeline_4c_gen.txt 2>/dev/null
t3=$(date +%s%N)
printf 'npu_prefill_ms=%d\nstate_ms=%d\ngpu_gen_ms=%d\n' $(( (t1-t0)/1000000 )) $(( (t2-t1)/1000000 )) $(( (t3-t2)/1000000 ))
tail -1 /tmp/pipeline_4c_npu.log
tail -2 /tmp/pipeline_4c_gen.txt
