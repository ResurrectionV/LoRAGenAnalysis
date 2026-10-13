"""SFT bank -> LoRAGen stage-1 files: lg/tensors/tXXX.pt {task, steps, w: {module: {A: [n, 28, 8, d_in], B: [n, 28, d_out, 8]}}}, n = 1 final + 20 collection steps."""

import glob, json, os, torch
from safetensors.torch import load_file
from stack import ROOT as R

os.makedirs(f"{R}/lg/tensors", exist_ok=True)
MODS = ["gate_proj", "up_proj", "down_proj"]
P = json.load(open(f"{R}/prompts.json"))
for k, v in P["density"].items():
    open(f"{R}/lg/tasks_{k}.txt", "w").write("\n".join(f"t{x:03d}" for x in v) + "\n")
for g in range(4):
    C = [torch.load(f) for f in sorted(glob.glob(f"{R}/sft/shard{g}/collect/step*.pt"))]
    tasks = C[0]["tasks"]
    assert len(C) == 20
    for k, v in enumerate(tasks):
        sd = load_file(f"{R}/sft/shard{g}/lora/t{v:03d}/adapter_model.safetensors")
        w = {}
        for m in MODS:
            A = [
                torch.stack(
                    [
                        sd[f"base_model.model.model.layers.{l}.mlp.{m}.lora_A.weight"]
                        for l in range(28)
                    ]
                )
            ] + [torch.stack([c["w"][f"{l}.{m}"][0][k] for l in range(28)]) for c in C]
            B = [
                torch.stack(
                    [
                        sd[f"base_model.model.model.layers.{l}.mlp.{m}.lora_B.weight"]
                        for l in range(28)
                    ]
                )
            ] + [torch.stack([c["w"][f"{l}.{m}"][1][k] for l in range(28)]) for c in C]
            w[m] = {"A": torch.stack(A).float(), "B": torch.stack(B).float()}
        torch.save(
            {"task": f"t{v:03d}", "steps": ["final"] + [f"step{i:03d}" for i in range(20)], "w": w},
            f"{R}/lg/tensors/t{v:03d}.pt",
        )
    print(
        "shard",
        g,
        len(tasks),
        "tasks",
        {m: (tuple(w[m]["A"].shape), tuple(w[m]["B"].shape)) for m in MODS},
        flush=True,
    )
    del C
print("done")
