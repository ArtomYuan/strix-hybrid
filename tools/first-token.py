import sys
import numpy as np
import torch
from transformers import Qwen3ForCausalLM

model_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/user/models/Qwen3-1.7B"
hidden_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/layer27_out.bin"
row = int(sys.argv[3]) if len(sys.argv) > 3 else -1

m = Qwen3ForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).to("xpu").eval()
h = np.fromfile(hidden_path, dtype=np.float32).reshape(-1, 2048)[row]
x = torch.from_numpy(h).to("xpu", dtype=torch.float16).view(1, 1, -1)
with torch.inference_mode():
    y = m.model.norm(x)
    logits = m.lm_head(y)[0, -1]
    top = torch.topk(logits, 5)
print("first_token", int(torch.argmax(logits).item()))
print("top", top.indices.tolist())
