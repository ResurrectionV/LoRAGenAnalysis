"""Convert LoRA pools to one tensor file per task.

Usage: prep_data.py OUT_DIR POOLS_JSON
"""

import json, sys, os, re, torch
from safetensors.torch import load_file

MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
OUT = sys.argv[1]
pools = json.load(open(sys.argv[2]))
os.makedirs(OUT, exist_ok=True)
pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")
for p in pools:
    o = f"{OUT}/{p['dataset']}.pt"
    if os.path.exists(o):
        continue
    steps = sorted(d for d in os.listdir(p["path"]) if d.startswith("step"))
    acc = {m: {"A": [], "B": []} for m in MODS}
    for s in steps:
        sd = load_file(f"{p['path']}/{s}/adapter_model.safetensors")
        cur = {m: {"A": {}, "B": {}} for m in MODS}
        for k, v in sd.items():
            g = pat.search(k)
            cur[g.group(2)][g.group(3)][int(g.group(1))] = v.float()
        for m in MODS:
            for ab in "AB":
                acc[m][ab].append(torch.stack([cur[m][ab][l] for l in range(len(cur[m][ab]))]))
    out = {m: {ab: torch.stack(acc[m][ab]) for ab in "AB"} for m in MODS}
    torch.save({"task": p["dataset"], "steps": steps, "w": out}, o)
    print(
        p["dataset"],
        len(steps),
        {m: tuple(out[m]["A"].shape[1:]) + tuple(out[m]["B"].shape[2:]) for m in MODS},
        flush=True,
    )
