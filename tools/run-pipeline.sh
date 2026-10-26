#!/bin/bash
set -e
cd "$HOME/source/strix-hybrid"
M="$HOME/models/Qwen3-1.7B-gptq-xpu.sx"
X="$HOME/source/mlir-aie/programming_examples/basic/matrix_multiplication/single_core/build/final_512x512x512_32x64x32.xclbin"
I="$HOME/source/mlir-aie/programming_examples/basic/matrix_multiplication/single_core/build/insts_512x512x512_32x64x32.bin"
IN=/tmp/hf_golden/layer0_in.bin
KV=/tmp/kv_pipeline
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
rm -rf "$KV"; mkdir -p "$KV"
t0=$(date +%s%N)
SX_ALL=1 SX_KV_DIR="$KV" ./sx-npu-all "$M" "$X" "$I" 0 "$IN" >/tmp/pipeline_npu.log 2>&1
t1=$(date +%s%N)
python3 tools/skv-to-state.py "$KV" /tmp/skv_state_pipeline.bin >/dev/null
t2=$(date +%s%N)
/tmp/state-generate "$HOME/models/Qwen3-1.7B-f16.gguf" /tmp/skv_state_pipeline.bin /tmp/ids512.txt 16 > /tmp/pipeline_gen.txt 2>/dev/null
t3=$(date +%s%N)
printf 'npu_prefill_ms=%d\nstate_ms=%d\ngpu_gen_ms=%d\n' $(( (t1-t0)/1000000 )) $(( (t2-t1)/1000000 )) $(( (t3-t2)/1000000 ))
tail -1 /tmp/pipeline_npu.log
tail -2 /tmp/pipeline_gen.txt
