import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

model_dir = sys.argv[1]
prompt = sys.argv[2]
out = sys.argv[3]
seq = int(sys.argv[4]) if len(sys.argv) > 4 else 512

tok = AutoTokenizer.from_pretrained(model_dir)
ids = tok(prompt, return_tensors="pt").input_ids[0]
real_len = min(int(ids.numel()), seq)
if ids.numel() > seq:
    ids = ids[:seq]
elif ids.numel() < seq:
    pad = torch.full((seq - ids.numel(),), tok.eos_token_id, dtype=ids.dtype)
    ids = torch.cat([ids, pad])

t0 = time.time()
m = Qwen3ForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).to("xpu").eval()
load_s = time.time() - t0

t1 = time.time()
with torch.inference_mode():
    h = m.model.embed_tokens(ids.to("xpu")).float().cpu().numpy()
compute_s = time.time() - t1
h.astype(np.float32).tofile(out)
print("real_len", real_len)
print("tokens", ids.tolist())
print("wrote", out, h.shape)
print("timing", f"load_s={load_s:.3f} compute_s={compute_s:.3f}")
