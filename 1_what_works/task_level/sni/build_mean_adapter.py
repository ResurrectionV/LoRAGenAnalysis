"""Mean-adapter reference: the mean of the 220 training-task SFT adapters in dW space (mean over tasks of (alpha / r) B A per
module), merged into the base weights and saved as a standalone model (evaluate it with eval_engine.py --model OUT_DIR).
Saved in float32: the mean update is about 7e-4 of the weight norm, below bfloat16 resolution.
usage: build_mean_adapter.py OUT_DIR"""
import json, sys, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from sni_common import SNI_DIR as W, MODEL, read_list
out = sys.argv[1]; dev = "cuda"
tasks = read_list("train220"); cfg = json.load(open(f"{W}/bank/lora/{tasks[0]}/adapter_config.json")); sc = cfg["lora_alpha"] / cfg["r"]
acc = {}
for t in tasks:
    sd = load_file(f"{W}/bank/lora/{t}/adapter_model.safetensors", device=dev)
    for k in sd:
        if k.endswith("lora_A.weight"):
            base = k[:-len(".lora_A.weight")]; d = sd[base + ".lora_B.weight"].float() @ sd[k].float(); acc[base] = d if base not in acc else acc[base] + d
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev); P = dict(model.named_parameters())
with torch.no_grad():
    for base, d in acc.items(): P[base.replace("base_model.model.", "", 1) + ".weight"].add_(d * (sc / len(tasks)))
assert len(acc) == 196
model.save_pretrained(out); AutoTokenizer.from_pretrained(MODEL).save_pretrained(out); print("saved", out)
