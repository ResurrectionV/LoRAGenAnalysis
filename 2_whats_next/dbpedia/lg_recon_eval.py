"""Functional check of the LoRAGen VAE: encode the final SFT LoRA of a task (posterior mean), decode, evaluate the decoded LoRA on the 400 test texts."""

import json, sys, numpy as np, pandas as pd, torch
from stack import *
import os

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level/loragen"
    ),
)
from model import LoRAVAE

src = sys.argv[1]
ckpt = sys.argv[2] if len(sys.argv) > 2 else "vae_best.pt"
P = json.load(open(f"{ROOT}/prompts.json"))
dev = torch.device("cuda")
CH = 16
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
yn = [tok.encode("yes", add_special_tokens=False)[0], tok.encode("no", add_special_tokens=False)[0]]
te = pd.read_parquet(f"{ROOT}/texts/test.parquet")
Xte, Mte = encode(tok, te.text.tolist())
cls = torch.tensor(te.cls.values, device=dev)
meta = json.load(open(f"{src}/vae/meta.json"))
net = LoRAVAE(
    {m: tuple(v) for m, v in meta["shapes"].items()},
    meta["rank"],
    meta["layers"],
    **meta.get("vae_kw", {}),
).to(dev)
net.load_state_dict(torch.load(f"{src}/vae/{ckpt}"))
net.eval()
mods = list(meta["mods"])
import re

DENS = re.search(r"lg(\d+)", src).group(1)
tasks = P["unseen"] + P["density"][DENS][:44]
W = attach(model, CH, list(range(28)), mods)
res = {"seen": [], "unseen": []}
cs = {"seen": [], "unseen": []}
for c in range(0, len(tasks), CH):
    grp = tasks[c : c + CH]
    D = [torch.load(f"{ROOT}/lg/tensors/t{v:03d}.pt")["w"] for v in grp]
    w = {
        m: (
            torch.stack([d[m]["A"][0] for d in D]).to(dev),
            torch.stack([d[m]["B"][0] for d in D]).to(dev),
        )
        for m in mods
    }
    with torch.no_grad():
        r = net.decode(net.encode(w).chunk(2, -1)[0])
        for m in mods:
            for l in range(28):
                W[(l, m)].A.data[: len(grp)] = r[m][0][:, l]
                W[(l, m)].B.data[: len(grp)] = r[m][1][:, l]
        ip = lambda X, Y: sum(
            ((X[m][1].transpose(-1, -2) @ Y[m][1]) * (X[m][0] @ Y[m][0].transpose(-1, -2)))
            .flatten(1)
            .sum(1)
            for m in mods
        )  # <B1 A1, B2 A2> through r x r Gram matrices
        num, n1, n2 = ip(r, w), ip(r, r), ip(w, w)
        mg = torch.cat(
            [
                margins(model, W, Xte[i : i + 100].to(dev), Mte[i : i + 100].to(dev), CH, yn, CH)
                for i in range(0, len(te), 100)
            ],
            1,
        )[: len(grp)]
    Y = torch.tensor([P["tasks"][str(v)]["bits"] for v in grp], dtype=torch.bool, device=dev)[
        :, cls
    ]
    ba = balanced_acc(mg > 0, Y)
    pc = torch.stack([((mg > 0) == Y)[:, cls == k].float().mean(1) for k in range(8)], 1)
    for j, v in enumerate(grp):
        k = P["tasks"][str(v)]["role"]
        res[k].append((float(ba[j]), int((pc[j] >= 0.9).all())))
        cs[k].append(float(num[j] / (n1[j] * n2[j]).sqrt()))
for k in res:
    print(
        f"{ckpt} reconstructed LoRA, {k:6s} tasks n={len(res[k]):2d}: balanced acc "
        f"{np.mean([x[0] for x in res[k]]):5.1f} (min {min(x[0] for x in res[k]):.1f}) | all 8 "
        f"classes right {100 * np.mean([x[1] for x in res[k]]):5.1f}% | dW cosine "
        f"{np.mean(cs[k]):.3f}",
        flush=True,
    )
