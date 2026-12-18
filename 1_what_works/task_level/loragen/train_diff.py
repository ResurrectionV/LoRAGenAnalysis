"""LoRAGen stage 2: conditional latent diffusion."""

import argparse, json, math, copy, sys, time, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from model import LoRAVAE

ap = argparse.ArgumentParser()
ap.add_argument("--data")
ap.add_argument("--vae")
ap.add_argument("--emb")
ap.add_argument("--out")
ap.add_argument("--steps", type=int, default=10010)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--T", type=int, default=500)
ap.add_argument("--lr", type=float, default=8e-5)
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--N", type=int, default=4)
ap.add_argument("--cond", default="random", choices=["random", "mean"])
ap.add_argument("--init", default="")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"
meta = json.load(open(f"{a.vae}/meta.json"))
E = torch.load(a.emb)

from denoiser import Denoiser


def main():
    net = LoRAVAE(
        {m: tuple(v) for m, v in meta["shapes"].items()},
        meta["rank"],
        meta["layers"],
        **meta.get("vae_kw", {}),
    ).to(dev)
    net.load_state_dict(torch.load(f"{a.vae}/vae_best.pt"))
    net.eval()
    files = [f"{a.data}/{t}.pt" for t in meta["tasks"]]
    Z = []
    with torch.no_grad():
        for f in files:
            d = torch.load(f)["w"]
            n = d[meta["mods"][0]]["A"].shape[0]
            for i in range(0, n, 10):
                w = {
                    m: (d[m]["A"][i : i + 10].to(dev), d[m]["B"][i : i + 10].to(dev))
                    for m in meta["mods"]
                }
                Z.append(net.encode(w).chunk(2, -1)[0].cpu())  # posterior mean
    Z = torch.cat(Z)
    tid = torch.tensor(meta["task_id"])
    val = torch.zeros(len(Z), dtype=torch.bool)
    val[meta["val_idx"]] = True
    mean = Z[~val].mean(0, keepdim=True)
    std = Z[~val].std().item()
    scale = std
    X = (
        ((Z - mean) / std).permute(0, 2, 1).contiguous()
    )  # [n, C=64, L=392], per-position centred, unit global std
    print(
        "latents",
        tuple(X.shape),
        "scale %.4f" % scale,
        "| per-dim std %.4f" % X.std().item(),
        flush=True,
    )
    tr = torch.nonzero(~val).squeeze(1)
    C, L = X.shape[1:]
    model = Denoiser(C, L, d=a.d, N=a.N).to(dev)
    if a.init:
        ck0 = torch.load(a.init, map_location=dev)
        model.load_state_dict(ck0["model"])
        print("init from", a.init, flush=True)
    ema = copy.deepcopy(model).eval()
    if a.init:
        ema.load_state_dict(ck0["ema"])
    print("denoiser params %.3fM" % (sum(p.numel() for p in model.parameters()) / 1e6))
    betas = torch.linspace(1e-4 * 1000 / a.T, 0.02 * 1000 / a.T, a.T, dtype=torch.float64)
    ac = torch.cumprod(1 - betas, 0).float().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99))
    Etr = [
        (
            (E[t]["train_mean"] if "train_mean" in E[t] else E[t]["train"].mean(0, keepdim=True))
            if a.cond == "mean"
            else E[t]["train"]
        )
        for t in meta["tasks"]
    ]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ix = tr[torch.randint(len(tr), (a.bs,))]
        x0 = X[ix].to(dev)
        c = torch.stack([Etr[tid[i]][np.random.randint(len(Etr[tid[i]]))] for i in ix.tolist()]).to(
            dev
        )
        t = torch.randint(0, a.T, (a.bs,), device=dev)
        n = torch.randn_like(x0)
        sa = ac[t].sqrt()[:, None, None]
        sb = (1 - ac[t]).sqrt()[:, None, None]
        v = sa * n - sb * x0
        loss = F.mse_loss(model(sa * x0 + sb * n, t, c), v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.995)
        if step % 2000 == 0 or step == 1:
            print(f"step {step:6d} loss {loss.item():.5f} {time.time()-t0:.0f}s", flush=True)
        if step % 10000 == 0:
            torch.save(
                {
                    "ema": ema.state_dict(),
                    "model": model.state_dict(),
                    "scale": scale,
                    "mean": mean,
                    "C": C,
                    "L": L,
                    "T": a.T,
                    "d": a.d,
                    "N": a.N,
                    "step": step,
                },
                f"{a.out}/diff_step{step}.pt",
            )
    torch.save(
        {
            "ema": ema.state_dict(),
            "model": model.state_dict(),
            "scale": scale,
            "mean": mean,
            "C": C,
            "L": L,
            "T": a.T,
            "d": a.d,
            "N": a.N,
        },
        f"{a.out}/diff.pt",
    )
    print("done")


if __name__ == "__main__":
    main()
