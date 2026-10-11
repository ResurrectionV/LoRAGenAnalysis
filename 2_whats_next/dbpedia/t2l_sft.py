"""T2L (hypernetwork, SFT-loss training) on one density level of the DBpedia read-out benchmark.
Same hypernetwork as 1_what_works/task_level/t2l (size M, gte-large requirement embedding) and the same LoRA placement as the SFT LoRAs (rank 8, alpha 16,
MLP modules of all 28 layers). The T2L objective (task loss through the frozen LLM) is kept, with the training signal of stack.py:
 - every step: K tasks, one random training requirement each -> K generated adapters applied in the same forward pass (per-row LoRA);
 - per task b texts, half "yes" half "no" (class-balanced); loss = cross-entropy of the next token at the answer position;
 - the last linear layer of the output heads uses lr * head_mult (default 0.01); with the full lr the generated weights move ~100x faster than in
   SFT and training diverges (gradient norm 1e4-1e6 within 400 steps);
 - generated adapter is a no-op at init (lora_init_calibrate), requirement embeddings standardised (folded into the first layer when saving).
usage: t2l_sft.py DENSITY OUT_DIR --steps 6000 --lr 1e-5 --head-mult 0.1 [--K 8 --b 8 --seed S]"""
import argparse, json, math, os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from stack import ROOT, MODEL, encode, balanced_acc, AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(HERE, "../../1_what_works/task_level/t2l")); from t2l import TextEncoder, build_t2l
ap = argparse.ArgumentParser(); ap.add_argument("dens"); ap.add_argument("out"); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--K", type=int, default=8); ap.add_argument("--b", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--variant", default="M"); ap.add_argument("--init", default=""); ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--head-mult", type=float, default=0.01); a = ap.parse_args()
P = json.load(open(f"{ROOT}/prompts.json")); dev = torch.device("cuda"); torch.manual_seed(a.seed); np.random.seed(a.seed); os.makedirs(a.out, exist_ok=True)
seen, un = P["density"][a.dens], P["unseen"]; MODS = ["gate_proj", "up_proj", "down_proj"]; L, r, SCALE = 28, 8, 2.0; bits_ = lambda v: P["tasks"][str(v)]["bits"]
class GenLoRA(nn.Module):   # wrapped Linear: out + scale * B_k A_k x, with (A, B) of the K tasks set from outside before every forward
    def __init__(self, lin): super().__init__(); self.lin = lin; self.A = self.B = None
    def forward(self, x):
        out = self.lin(x)
        if self.A is None: return out
        n, T, d = x.shape; k = self.A.shape[0]; h = torch.bmm(x.reshape(k, n // k * T, d).to(self.A.dtype), self.A.transpose(1, 2)); return out + SCALE * torch.bmm(h, self.B.transpose(1, 2)).reshape(n, T, -1).to(out.dtype)
tok = AutoTokenizer.from_pretrained(MODEL); model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval(); model.config.use_cache = False
for p in model.parameters(): p.requires_grad_(False)
W = {}
for l in range(L):
    for m in MODS: w = GenLoRA(getattr(model.model.layers[l].mlp, m)); setattr(model.model.layers[l].mlp, m, w); W[(l, m)] = w
md = {m: (W[(0, m)].lin.in_features, W[(0, m)].lin.out_features) for m in MODS}; yn = [tok.encode("yes", add_special_tokens=False)[0], tok.encode("no", add_special_tokens=False)[0]]
tr, te = pd.read_parquet(f"{ROOT}/texts/train.parquet"), pd.read_parquet(f"{ROOT}/texts/test.parquet"); Xtr, Mtr = encode(tok, tr.text.tolist()); Xte, Mte = encode(tok, te.text.tolist()); ctr = tr.cls.values; cte = torch.tensor(te.cls.values, device=dev)
enc = TextEncoder("Alibaba-NLP/gte-large-en-v1.5").to(dev)
def emb(tx): return torch.cat([enc.encode(tx[i:i + 64]).float() for i in range(0, len(tx), 64)])
Es = torch.stack([emb(P["tasks"][str(v)]["train"]) for v in seen]); mu, sd = Es.flatten(0, 1).mean(0), Es.flatten(0, 1).std(0) + 1e-6; Es = (Es - mu) / sd                   # [n, 20, d]
Eu = (torch.stack([emb(P["tasks"][str(v)]["train"][:3] + P["tasks"][str(v)]["train"][-3:]) for v in un]) - mu) / sd                                                           # [20, 6, d]
net = build_t2l(a.variant, d_text=enc.d_text, num_layers=L, module_dims=md, lora_rank=r).to(dev); d_text = enc.d_text; del enc; torch.cuda.empty_cache()
if a.init:   # checkpoint with the standardisation folded in (raw embeddings): undo the folding so that it matches this run's standardised inputs
    net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
    with torch.no_grad(): Wp = net.proj_in.weight; net.proj_in.bias += (Wp[:, :d_text] * mu.to(dev)).sum(1); Wp[:, :d_text] *= sd.to(dev)
    print("init from", a.init, flush=True)
else: net.lora_init_calibrate(Es.flatten(0, 1)[:64].to(dev))
print(f"T2L-{a.variant} {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M | density {a.dens}: {len(seen)} training tasks | {a.steps} steps x {a.K} tasks x {a.b} texts | lr {a.lr}", flush=True)
lidx = torch.arange(L, device=dev)
def set_adapters(e):   # e [k, d] -> generate and install the k adapters
    k = e.shape[0]; x = e[:, None, :].expand(k, L, -1).reshape(k * L, -1); li = lidx.repeat(k)
    for m in MODS:
        A, Bm = net(x, li, m); A = A.reshape(k, L, r, -1).to(torch.bfloat16); Bm = Bm.reshape(k, L, -1, r).to(torch.bfloat16)
        for l in range(L): W[(l, m)].A = A[:, l]; W[(l, m)].B = Bm[:, l]
def last_logits(ids, att): return model.lm_head(model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -1, :]).float()
@torch.no_grad()
def evaluate(E, tasks, n_desc):   # balanced accuracy and "every class on the right side" of generated adapters on the 400 test texts
    net.eval(); ba, d8 = [], []
    for j in range(n_desc):
        for i in range(0, len(tasks), 10):
            g = tasks[i:i + 10]; k = len(g); set_adapters(E[i:i + k, j].to(dev)); mg = []
            for c in range(0, len(te), 50): lg = last_logits(Xte[c:c + 50].repeat(k, 1).to(dev), Mte[c:c + 50].repeat(k, 1).to(dev)); mg.append((lg[:, yn[0]] - lg[:, yn[1]]).reshape(k, -1))
            mg = torch.cat(mg, 1); Y = torch.tensor([bits_(v) for v in g], dtype=torch.bool, device=dev)[:, cte]; ba += balanced_acc(mg > 0, Y).tolist()
            pc = torch.stack([((mg > 0) == Y)[:, cte == q].float().mean(1) for q in range(8)], 1); d8 += (pc > 0.5).all(1).float().tolist()
    net.train(); return float(np.mean(ba)), 100 * float(np.mean(d8))
POS = [np.flatnonzero(np.array(bits_(v))[ctr] == 1) for v in seen]; NEG = [np.flatnonzero(np.array(bits_(v))[ctr] == 0) for v in seen]; rng = np.random.RandomState(a.seed)
last = [p for h in net.heads.values() for p in h[-1].parameters()]; ids_ = {id(p) for p in last}   # the last linear layer fans out to r*(d_in+d_out) from a 256-d bottleneck: one Adam step of size lr moves
opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in ids_], "lr": a.lr}, {"params": last, "lr": a.lr * a.head_mult}], weight_decay=0.0); warm = 300   # every generated entry by ~lr*200, vs 2e-4 per step in SFT -> its lr is scaled down
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, a.steps - warm)))))
def save(tag):
    sdict = {k: v.clone() for k, v in net.state_dict().items()}; Wt = sdict["proj_in.weight"][:, :d_text] / sd.to(dev); sdict["proj_in.bias"] = sdict["proj_in.bias"] - (Wt * mu.to(dev)).sum(1); sdict["proj_in.weight"][:, :d_text] = Wt
    torch.save({"model": sdict, "step": step, "cfg": {"variant": a.variant, "total_steps": a.steps, "lr": a.lr}, "module_dims": md, "num_layers": L, "lora_rank": r, "lora_alpha": 16.0, "target_modules": MODS, "base": MODEL,
                "text_encoder": "Alibaba-NLP/gte-large-en-v1.5", "training": "sft loss, K tasks per step"}, f"{a.out}/{tag}")
t0 = time.time(); run = 0.0; hist = []; step = 0
for step in range(1, a.steps + 1):
    ti = rng.choice(len(seen), a.K, replace=False); rows = np.stack([np.concatenate([rng.choice(POS[t], a.b // 2), rng.choice(NEG[t], a.b - a.b // 2)]) for t in ti]).reshape(-1)
    set_adapters(Es[torch.as_tensor(ti), torch.as_tensor(rng.randint(0, 20, a.K))].to(dev)); lg = last_logits(Xtr[rows].to(dev), Mtr[rows].to(dev))
    y = torch.tensor(np.stack([np.array(bits_(seen[t]))[ctr[rw]] for t, rw in zip(ti, rows.reshape(a.K, -1))]).reshape(-1), device=dev).bool(); loss = F.cross_entropy(lg, torch.where(y, yn[0], yn[1]))
    opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); run += loss.item()
    if step % 50 == 0:
        msg = f"step {step:6d} loss {run / 50:.4f} gnorm {float(gn):.2f} lr {sch.get_last_lr()[0]:.1e}"; run = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            s_ba, s_d8 = evaluate(Es[:20, :1], seen[:20], 1); u_ba, u_d8 = evaluate(Eu[:, ::3], un, 2); hist.append(dict(step=step, seen=s_ba, unseen=u_ba, unseen_dir=u_d8)); json.dump(hist, open(f"{a.out}/history.json", "w"))
            msg += f" | bal. acc seen {s_ba:.1f}  unseen {u_ba:.1f} (all 8 classes on the right side {u_d8:.0f}%)"
        print(msg + f" | {time.time() - t0:.0f}s", flush=True)
    if step % 2000 == 0: save(f"t2l_step{step:06d}.pt")
for w in W.values(): w.A = w.B = None
save("t2l_final.pt"); print("saved", f"{a.out}/t2l_final.pt", flush=True)
