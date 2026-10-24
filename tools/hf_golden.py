import os
import torch, numpy as np
from transformers import AutoTokenizer, Qwen3ForCausalLM

MODEL = "/home/user/models/Qwen3-1.7B"
OUT = "/home/user/hf_golden"
os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL)
text = ("The quick brown fox jumps over the lazy dog. " * 80)
ids = tok(text, return_tensors="pt").input_ids
if ids.shape[1] < 512:
    ids = torch.cat([ids, ids[:, :512 - ids.shape[1]]], dim=1)
ids = ids[:, :512]
print("ids", tuple(ids.shape), flush=True)

model = Qwen3ForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True)
model.eval()

cap = {}

def hook(name):
    def fn(module, args, output):
        x = args[0] if len(args) else None
        y = output[0] if isinstance(output, tuple) else output
        cap[name + "_in"] = x.detach().float().cpu().numpy()
        cap[name + "_out"] = y.detach().float().cpu().numpy()
    return fn

model.model.norm.register_forward_hook(hook("final_norm"))
model.model.layers[0].register_forward_hook(hook("layer0"))
model.model.layers[8].register_forward_hook(hook("layer8"))

with torch.no_grad():
    model(ids)

for k, v in cap.items():
    v.astype(np.float32).tofile(os.path.join(OUT, k + ".bin"))
    print(k, tuple(v.shape), float(np.abs(v).max()), float(np.abs(v).mean()), flush=True)
