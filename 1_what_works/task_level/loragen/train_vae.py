"""LoRAGen stage 1: VAE training with the release hyper-parameters."""

import argparse, json, os, glob, time, torch, numpy as np, torch.distributed as dist

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
LOCAL = int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:
    dist.init_process_group("nccl")
    torch.cuda.set_device(LOCAL)
from model import LoRAVAE, dir_loss, spec_loss

ap = argparse.ArgumentParser()
ap.add_argument("--data")
ap.add_argument("--out")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1.115e-3)
ap.add_argument("--val-frac", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--train-tasks", default="")
ap.add_argument("--bs-eval", type=int, default=0)
ap.add_argument("--enc-hidden", type=int, default=128)
ap.add_argument("--dec-hidden", type=int, default=256)
ap.add_argument("--experts", type=int, default=4)
ap.add_argument("--latent", type=int, default=64)
ap.add_argument("--init", default="")
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = f"cuda:{LOCAL}"
os.makedirs(a.out, exist_ok=True)
files = sorted(glob.glob(f"{a.data}/*.pt"))
if a.train_tasks:
    keep = set(l.strip() for l in open(a.train_tasks) if l.strip())
    files = [f for f in files if os.path.basename(f)[:-3] in keep]
tasks, W = [], {}
for f in files:
    d = torch.load(f)
    tasks.append(d["task"])
    for m, ab in d["w"].items():
        W.setdefault(m, {"A": [], "B": []})
        W[m]["A"].append(ab["A"])
        W[m]["B"].append(ab["B"])
mods = list(W)
n_per = [len(torch.load(f)["steps"]) for f in files]
W = {m: (torch.cat(W[m]["A"]).pin_memory(), torch.cat(W[m]["B"]).pin_memory()) for m in mods}
task_id = np.concatenate([[i] * n for i, n in enumerate(n_per)])
Ntot = len(task_id)
rng = np.random.RandomState(a.seed)
val = np.zeros(Ntot, bool)
for i in range(len(tasks)):
    idx = np.flatnonzero(task_id == i)
    val[rng.choice(idx, max(1, int(len(idx) * a.val_frac)), replace=False)] = True
tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
shapes = {m: (W[m][0].shape[-1], W[m][1].shape[-2]) for m in mods}
r = W[mods[0]][0].shape[-2]
L = W[mods[0]][0].shape[1]
if RANK == 0:
    json.dump(
        {
            "tasks": tasks,
            "mods": mods,
            "shapes": shapes,
            "rank": r,
            "layers": L,
            "val_idx": va_idx.tolist(),
            "task_id": task_id.tolist(),
            "vae_kw": {
                "latent": a.latent,
                "enc_hidden": a.enc_hidden,
                "dec_hidden": a.dec_hidden,
                "experts": a.experts,
            },
        },
        open(f"{a.out}/meta.json", "w"),
    )
net = LoRAVAE(
    shapes,
    r,
    L,
    latent=a.latent,
    enc_hidden=a.enc_hidden,
    dec_hidden=a.dec_hidden,
    experts=a.experts,
).to(dev)
raw = net
if WORLD > 1:
    net = torch.nn.parallel.DistributedDataParallel(
        net, device_ids=[LOCAL], find_unused_parameters=True
    )
if RANK == 0:
    print(
        "VAE params %.1fM | train %d val %d | tasks %d"
        % (sum(p.numel() for p in net.parameters()) / 1e6, len(tr_idx), len(va_idx), len(tasks)),
        flush=True,
    )
opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.5, 0.9))


def batch(ix):
    ix = torch.as_tensor(ix)
    return {
        m: (W[m][0][ix].to(dev, non_blocking=True), W[m][1][ix].to(dev, non_blocking=True))
        for m in mods
    }


def losses(w, sample):
    rec, mu, kl = net(w, sample)
    d = s = 0.0
    for m in mods:
        d = d + dir_loss(rec[m][0], rec[m][1], w[m][0], w[m][1])
        s = s + spec_loss(rec[m][0], rec[m][1], w[m][0], w[m][1])
    return d / len(mods), s / len(mods), kl


step = 0
best = 1e9
t0 = time.time()
hist = []
if a.init:
    raw.load_state_dict(torch.load(a.init, map_location=dev))
    step = 100000
    RANK == 0 and print("init from", a.init, "(schedules start past their warm-up)", flush=True)
for ep in range(a.epochs):
    net.train()
    perm = np.random.permutation(tr_idx)[RANK::WORLD]
    agg = []
    for i in range(0, len(perm) - a.bs + 1, a.bs):
        raw.set_tau(1.5 + (1.2 - 1.5) * min(1.0, step / 2000))
        d, s, kl = losses(batch(perm[i : i + a.bs]), True)
        loss = 1.0 * d + 2.0 * s + 1e-6 * kl + 1e-5 * min(1.0, step / 1000) * raw.last_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        agg.append([d.item(), s.item(), kl.item()])
        if not np.isfinite(loss.item()):
            raise SystemExit(f"non-finite loss at step {step}")
    net.eval()
    v = []
    with torch.no_grad():
        for i in range(0, len(va_idx), a.bs):
            d, s, kl = losses(batch(va_idx[i : i + a.bs]), False)
            v.append([d.item(), s.item()])
    if RANK != 0:
        continue
    tr = np.mean(agg, 0)
    v = np.mean(v, 0)
    hist.append(
        {
            "epoch": ep + 1,
            "step": step,
            "train_dir": tr[0],
            "train_spec": tr[1],
            "kl": tr[2],
            "val_dir": v[0],
            "val_spec": v[1],
        }
    )
    print(
        f"ep {ep+1:3d} step {step:6d} | train dir {tr[0]:.4f} spec {tr[1]:.5f} kl {tr[2]:.1f} | "
        f"val dir {v[0]:.4f} (cos {1-v[0]:.4f}) spec {v[1]:.5f} | {time.time()-t0:.0f}s",
        flush=True,
    )
    json.dump(hist, open(f"{a.out}/history.json", "w"))
    if v[0] + 2 * v[1] < best:
        best = v[0] + 2 * v[1]
        torch.save(raw.state_dict(), f"{a.out}/vae_best.pt")
if RANK == 0:
    torch.save(raw.state_dict(), f"{a.out}/vae_last.pt")
    print("done", flush=True)
