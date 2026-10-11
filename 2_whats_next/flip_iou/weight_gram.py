"""Pairwise dW inner products between LoRA adapters without materialising dW:  <B1 A1, B2 A2> = sum((B1^T B2) * (A1 A2^T))  per (layer, module) cell.
Input: a json list [{"name":..., "path": dir with adapter_model.safetensors, ...meta}], output: npz with G [N, N] (sum over cells), Gc [C, N, N] per cell
(optional), names, cells.   usage: weight_gram.py LIST.json OUT.npz [--cells]"""
import json, re, sys, numpy as np, torch
from safetensors.torch import load_file
lst = json.load(open(sys.argv[1])); out = sys.argv[2]; keep_cells = "--cells" in sys.argv; dev = "cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"
pat = re.compile(r"layers\.(\d+)\..*?\.(\w+)_proj\.lora_([AB])"); A, B = {}, {}
for i, it in enumerate(lst):
    sd = load_file(it["path"] + "/adapter_model.safetensors")
    for k, v in sd.items():
        m = pat.search(k)
        if not m: continue
        c = (int(m.group(1)), m.group(2)); (A if m.group(3) == "A" else B).setdefault(c, [None] * len(lst))[i] = v.float()
cells = sorted(A); N = len(lst); G = torch.zeros(N, N, dtype=torch.float64); Gc = []
for c in cells:
    a = torch.stack(A[c]).to(dev); b = torch.stack(B[c]).to(dev); g = torch.zeros(N, N, device=dev)       # a [N, r, in], b [N, out, r]
    for s in range(0, N, 64):
        aa = torch.einsum("ipk,jqk->ijpq", a[s:s + 64], a); bb = torch.einsum("ikp,jkq->ijpq", b[s:s + 64], b); g[s:s + 64] = (aa * bb).sum((-1, -2))
    G += g.double().cpu(); Gc.append(g.cpu().numpy().astype(np.float32)) if keep_cells else None; del a, b
np.savez_compressed(out, G=G.numpy(), names=np.array([it["name"] for it in lst]), cells=np.array([f"{l}.{m}" for l, m in cells]), **({"Gc": np.stack(Gc)} if keep_cells else {}))
print("saved", out, N, "adapters", len(cells), "cells", dev, flush=True)
