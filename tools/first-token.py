import sys
import time
import numpy as np
import torch
from transformers import Qwen3ForCausalLM

model_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/user/models/Qwen3-1.7B"
hidden_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/layer27_out.bin"
row = int(sys.argv[3]) if len(sys.argv) > 3 else -1

h = np.fromfile(hidden_path, dtype=np.float32).reshape(-1, 2048)[row]

t0 = time.time()
m = Qwen3ForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).to("xpu").eval()
load_s = time.time() - t0

t1 = time.time()
x = torch.from_numpy(h).to("xpu", dtype=torch.float16).view(1, 1, -1)
with torch.inference_mode():
    y = m.model.norm(x)
    logits = m.lm_head(y)[0, -1]
    top = torch.topk(logits, 5)
top_idx = top.indices.tolist()
first = int(torch.argmax(logits).item())
compute_s = time.time() - t1

print("first_token", first)
print("top", top_idx)
print("logits", [float(v) for v in top.values.tolist()])
print("timing", f"load_s={load_s:.3f} compute_s={compute_s:.3f}")
