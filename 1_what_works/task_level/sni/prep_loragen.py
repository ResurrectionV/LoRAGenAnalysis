"""LoRAGen tensors for SNI: per task one file {task, steps, w: {module: {A: [21, L, r, in], B: [21, L, out, r]}}}, 21 = best-validation SFT LoRA + 20 collection snapshots."""

import sys, os, re, torch
from safetensors.torch import load_file
from sni_common import SNI_DIR as W

OUT = sys.argv[1]
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")
tasks = [l.strip() for l in open(sys.argv[2]) if l.strip()]
si, sn = map(int, (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
os.makedirs(OUT, exist_ok=True)
for t in tasks[si::sn]:
    o = f"{OUT}/{t}.pt"
    if os.path.exists(o):
        continue
    files = [f"{W}/bank/lora/{t}/adapter_model.safetensors"] + [
        f"{W}/bank/collect/{t}/step{i:03d}/adapter_model.safetensors" for i in range(20)
    ]
    acc = {m: {"A": [], "B": []} for m in MODS}
    for f in files:
        sd = load_file(f)
        cur = {m: {"A": {}, "B": {}} for m in MODS}
        assert len(sd) == 392, (f, len(sd))
        for k, v in sd.items():
            g = pat.search(k)
            cur[g.group(2)][g.group(3)][int(g.group(1))] = v.float()
        for m in MODS:
            for ab in "AB":
                acc[m][ab].append(torch.stack([cur[m][ab][l] for l in range(28)]))
    torch.save(
        {
            "task": t,
            "steps": ["final"] + [f"step{i:03d}" for i in range(20)],
            "w": {m: {ab: torch.stack(acc[m][ab]) for ab in "AB"} for m in MODS},
        },
        o,
    )
    print(t, flush=True)
