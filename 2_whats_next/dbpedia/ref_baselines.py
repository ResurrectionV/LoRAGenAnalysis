"""Reference adapters on the 20 unseen DBpedia tasks (no generator): mean of the training LoRAs of the given density level (argument: 98 / 70 / 50 / 30 / 10); the LoRA of the nearest training task
(a) by Hamming distance between the yes-sets (all nearest neighbours, averaged over them), (b) by FLAN-T5 similarity of the requirement text (what retrieval could do);
and the task's own SFT LoRA. Same test texts and metrics as eval_gen.py.  usage: ref_baselines.py DENSITY  -> ref_baselines_<DENSITY>.json"""
import json, numpy as np, pandas as pd, torch
from stack import *
from transformers import T5Tokenizer, T5EncoderModel
P = json.load(open(f"{ROOT}/prompts.json")); dev = torch.device("cuda"); MODS = ["gate_proj", "up_proj", "down_proj"]; import sys
DENS = sys.argv[1] if len(sys.argv) > 1 else "98"; seen, un = P["density"][DENS], P["unseen"]
tok = AutoTokenizer.from_pretrained(MODEL); model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval(); yn = [tok.encode("yes", add_special_tokens=False)[0], tok.encode("no", add_special_tokens=False)[0]]
te = pd.read_parquet(f"{ROOT}/texts/test.parquet"); Xte, Mte = encode(tok, te.text.tolist()); cls = torch.tensor(te.cls.values, device=dev); bits = lambda v: P["tasks"][str(v)]["bits"]
def load(v): w = torch.load(f"{ROOT}/lg/tensors/t{v:03d}.pt")["w"]; return {m: (w[m]["A"][0], w[m]["B"][0]) for m in MODS}
tk = T5Tokenizer.from_pretrained("google/flan-t5-large"); t5 = T5EncoderModel.from_pretrained("google/flan-t5-large").to(dev).eval()
@torch.no_grad()
def emb(tx):
    e = tk(tx, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev); h = t5(**e).last_hidden_state; m = e.attention_mask.unsqueeze(-1); return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)
Es = torch.stack([emb(P["tasks"][str(v)]["train"]).mean(0) for v in seen]); mean = None
for v in seen:
    w = load(v); mean = w if mean is None else {m: (mean[m][0] + w[m][0], mean[m][1] + w[m][1]) for m in MODS}
mean = {m: (mean[m][0] / len(seen), mean[m][1] / len(seen)) for m in MODS}; items = []   # (name, target task, adapter)
for u in un:
    items.append(("own SFT LoRA", u, load(u))); items.append(("mean of training LoRAs", u, mean)); hd = [sum(a != b for a, b in zip(bits(u), bits(v))) for v in seen]; dmin = min(hd)
    for v in [v for v, d in zip(seen, hd) if d == dmin]: items.append((f"nearest training task (yes-set, distance {dmin})", u, load(v)))
    for d in P["tasks"][str(u)]["train"][:3] + P["tasks"][str(u)]["train"][-3:]: j = int((Es @ emb([d])[0]).argmax()); items.append(("nearest training task (requirement text)", u, load(seen[j])))
CH = 16; W = attach(model, CH, list(range(28)), MODS); res = []
for c in range(0, len(items), CH):
    grp = items[c:c + CH]
    for j, (_, _, w) in enumerate(grp):
        for m in MODS:
            for l in range(28): W[(l, m)].A.data[j] = w[m][0][l].to(dev); W[(l, m)].B.data[j] = w[m][1][l].to(dev)
    with torch.no_grad(): mg = torch.cat([margins(model, W, Xte[i:i + 100].to(dev), Mte[i:i + 100].to(dev), CH, yn, CH) for i in range(0, len(te), 100)], 1)[:len(grp)]
    Y = torch.tensor([bits(u) for _, u, _ in grp], dtype=torch.bool, device=dev)[:, cls]; ba = balanced_acc(mg > 0, Y); pc = torch.stack([((mg > 0) == Y)[:, cls == k].float().mean(1) for k in range(8)], 1)
    for j, (n, u, _) in enumerate(grp): res.append(dict(name=n.split(" (yes-set")[0] + (" (yes-set)" if "yes-set" in n else ""), task=u, bal_acc=float(ba[j]), dir=int((pc[j] > 0.5).all()), all8=int((pc[j] >= 0.9).all()), wrong=int((pc[j] <= 0.5).sum())))
json.dump(res, open(f"{ROOT}/ref_baselines_{DENS}.json", "w"))
for n in dict.fromkeys(r["name"] for r in res):
    R_ = [r for r in res if r["name"] == n]; t = {}
    for r in R_: t.setdefault(r["task"], []).append(r)
    f = lambda k: np.mean([np.mean([x[k] for x in v]) for v in t.values()])   # average within a task first, then over the 20 tasks
    print(f"{n:42s} n={len(R_):3d} | balanced acc {f('bal_acc'):5.1f} | all 8 classes on the right side {100 * f('dir'):5.1f}% | all 8 classes >= 90% {100 * f('all8'):5.1f}% | wrong classes per adapter {f('wrong'):.2f}", flush=True)
