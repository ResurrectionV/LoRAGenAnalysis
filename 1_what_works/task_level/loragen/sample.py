"""Generate adapters: DDPM ancestral sampling (T steps, EMA denoiser) -> VAE decoder -> PEFT dir, n per task.
--cond mean: condition = mean embedding of the held-out descriptions, n samples; --cond random: one LoRA per held-out description.
Also writes VAE reconstructions of 2 held-out pool members per task.
usage: sample.py --run RUN_DIR --n 5 --cond mean     env: POOLS_JSON"""
import argparse, json, os, sys, shutil, glob, torch
from safetensors.torch import save_file
from model import LoRAVAE
from denoiser import Denoiser
ap = argparse.ArgumentParser(); ap.add_argument("--run"); ap.add_argument("--n", type=int, default=5); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cond", default="random", choices=["random", "mean"]); ap.add_argument("--tasks", default=""); ap.add_argument("--skip-recon", action="store_true"); a = ap.parse_args()
dev = "cuda"; torch.manual_seed(a.seed); R = a.run; meta = json.load(open(f"{R}/vae/meta.json")); E = torch.load(f"{R}/text_emb.pt")
pools = {p["dataset"]: p["path"] for p in json.load(open(os.environ.get("POOLS_JSON", "../pools.json")))}
net = LoRAVAE({m: tuple(v) for m, v in meta["shapes"].items()}, meta["rank"], meta["layers"], **meta.get("vae_kw", {})).to(dev); net.load_state_dict(torch.load(f"{R}/vae/vae_best.pt")); net.eval()
ck = torch.load(f"{R}/diff/diff.pt"); den = Denoiser(ck["C"], ck["L"], **{k: v for k, v in ck.items() if k in ("d", "N")}).to(dev); den.load_state_dict(ck["ema"]); den.eval(); T = ck["T"]; scale = ck["scale"]
betas = torch.linspace(1e-4 * 1000 / T, 0.02 * 1000 / T, T, dtype=torch.float64); al = 1 - betas; ac = torch.cumprod(al, 0); acp = torch.cat([torch.ones(1, dtype=torch.float64), ac[:-1]])
pv = betas * (1 - acp) / (1 - ac); c1 = betas * acp.sqrt() / (1 - ac); c2 = (1 - acp) * al.sqrt() / (1 - ac)
def key(l, m, ab): return f"base_model.model.model.layers.{l}.{'self_attn' if m in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{m}.lora_{ab}.weight"
def save(w, i, out, src):
    os.makedirs(out, exist_ok=True); sd = {}
    for m in meta["mods"]:
        for l in range(meta["layers"]): sd[key(l, m, "A")] = w[m][0][i, l].contiguous().cpu(); sd[key(l, m, "B")] = w[m][1][i, l].contiguous().cpu()
    save_file(sd, f"{out}/adapter_model.safetensors"); shutil.copy(f"{src}/adapter_config.json", f"{out}/adapter_config.json")
@torch.no_grad()
def ddpm(c):
    x = torch.randn(len(c), ck["C"], ck["L"], device=dev)
    for t in reversed(range(T)):
        tt = torch.full((len(c),), t, device=dev, dtype=torch.long); v = den(x, tt, c); a_ = ac[t].sqrt().item(); b_ = (1 - ac[t]).sqrt().item()
        x0 = (a_ * x - b_ * v).clamp(-4.0, 4.0); mean = c1[t].item() * x0 + c2[t].item() * x
        x = mean + (pv[t].clamp_min(1e-20).sqrt().item() * torch.randn_like(x) if t > 0 else 0)
    return x
val = set(meta["val_idx"]); tid = meta["task_id"]
TASKS = [l.strip() for l in open(a.tasks) if l.strip()] if a.tasks else meta["tasks"]
for task in TASKS:
    ti = meta["tasks"].index(task) if task in meta["tasks"] else None
    src = sorted(glob.glob(pools[task] + "/step*"))[0]
    c = (E[task]["test"].mean(0, keepdim=True).repeat(a.n, 1) if a.cond == "mean" else E[task]["test"][: a.n]).to(dev); z = (ddpm(c) * scale + ck["mean"].to(dev).permute(0, 2, 1)).permute(0, 2, 1)
    with torch.no_grad(): w = net.decode(z)
    for i in range(len(c)): save(w, i, f"{R}/generated/{task}/g{i}", src)
    if a.skip_recon or ti is None: print(task, "generated", len(c), flush=True); continue
    d = torch.load(f"{R}/tensors/{task}.pt")["w"]; first = tid.index(ti); vi = [j - first for j in sorted(val) if tid[j] == ti][:2]
    with torch.no_grad():
        x = {m: (d[m]["A"][vi].to(dev), d[m]["B"][vi].to(dev)) for m in meta["mods"]}; rec, _, _ = net(x, sample=False)
    for k in range(len(vi)): save(rec, k, f"{R}/recon/{task}/r{k}_step{201 + vi[k]:05d}", src)
    print(task, "generated", len(c), "recon", len(vi), flush=True)
print("done")
