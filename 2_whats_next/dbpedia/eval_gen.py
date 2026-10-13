"""Evaluate a generator on the 400 test texts: every requirement -> one generated LoRA -> yes/no on every text (no requirement in the prompt).

Usage: eval_gen.py t2l CKPT OUT.json
"""

import json, os, sys, numpy as np, pandas as pd, torch
from stack import *

TL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level")
kind, src, out = sys.argv[1:4]
P = json.load(open(f"{ROOT}/prompts.json"))
dev = torch.device("cuda")
CH = int(os.environ.get("EVAL_CH", 16))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
yn = [tok.encode("yes", add_special_tokens=False)[0], tok.encode("no", add_special_tokens=False)[0]]
te = pd.read_parquet(f"{ROOT}/texts/test.parquet")
Xte, Mte = encode(tok, te.text.tolist())
cls = torch.tensor(te.cls.values, device=dev)
items = []
if kind == "t2l":
    sys.path.insert(0, f"{TL}/t2l")
    from t2l import TextEncoder, build_t2l

    ck = torch.load(src, map_location="cpu", weights_only=False)
    md = {m: tuple(d) for m, d in ck["module_dims"].items()}
    enc = TextEncoder(ck.get("text_encoder", "Alibaba-NLP/gte-large-en-v1.5")).to(dev)
    hyper = build_t2l(
        ck["cfg"]["variant"],
        d_text=enc.d_text,
        num_layers=ck["num_layers"],
        module_dims=md,
        lora_rank=ck["lora_rank"],
    ).to(dev)
    hyper.load_state_dict(ck["model"])
    hyper.eval()
    mods = sorted(md)
    for v, t in P["tasks"].items():
        seen = t["role"] == "seen"
        for k, ds in (
            (
                "train templates",
                t["train"][:1] + t["train"][-1:] if seen else t["train"][:3] + t["train"][-3:],
            ),
            ("held-out inclusion", t["heldout_inclusion"]),
            ("held-out exclusion", t["heldout_exclusion"]),
            ("abstract", t["abstract"]),
        ):
            items += [dict(task=int(v), role=t["role"], kind=k, desc=d) for d in ds]

    def fill(W, j, it):
        with torch.no_grad():
            for (l, m), (A, B) in hyper.generate_all(enc.encode([it["desc"]])[0].to(dev)).items():
                W[(l, m)].A.data[j] = A.float()
                W[(l, m)].B.data[j] = B.float()

elif (
    kind == "loragen"
):  # src = run dir with vae/ and diff/; one DDPM sample per requirement, conditioned on its FLAN-T5 embedding
    sys.path.insert(0, f"{TL}/loragen")
    from model import LoRAVAE
    from denoiser import Denoiser
    from transformers import T5Tokenizer, T5EncoderModel

    meta = json.load(open(f"{src}/vae/meta.json"))
    net = LoRAVAE(
        {m: tuple(v) for m, v in meta["shapes"].items()},
        meta["rank"],
        meta["layers"],
        **meta.get("vae_kw", {}),
    ).to(dev)
    net.load_state_dict(torch.load(f"{src}/vae/vae_best.pt"))
    net.eval()
    ck = torch.load(f"{src}/diff/diff.pt")
    den = Denoiser(ck["C"], ck["L"], **{k: v for k, v in ck.items() if k in ("d", "N")}).to(dev)
    den.load_state_dict(ck["ema"])
    den.eval()
    T_ = ck["T"]
    scale = ck["scale"]
    mean = ck["mean"].to(dev)
    betas = torch.linspace(1e-4 * 1000 / T_, 0.02 * 1000 / T_, T_, dtype=torch.float64)
    al = 1 - betas
    ac = torch.cumprod(al, 0)
    acp = torch.cat([torch.ones(1, dtype=torch.float64), ac[:-1]])
    pv = betas * (1 - acp) / (1 - ac)
    c1 = betas * acp.sqrt() / (1 - ac)
    c2 = (1 - acp) * al.sqrt() / (1 - ac)
    torch.manual_seed(0)

    @torch.no_grad()
    def ddpm(c):  # as task_level/loragen/sample.py
        x = torch.randn(len(c), ck["C"], ck["L"], device=dev)
        for t in reversed(range(T_)):
            tt = torch.full((len(c),), t, device=dev, dtype=torch.long)
            v = den(x, tt, c)
            a_ = ac[t].sqrt().item()
            b_ = (1 - ac[t]).sqrt().item()
            x0 = (a_ * x - b_ * v).clamp(-4.0, 4.0)
            m_ = c1[t].item() * x0 + c2[t].item() * x
            x = m_ + (pv[t].clamp_min(1e-20).sqrt().item() * torch.randn_like(x) if t > 0 else 0)
        return x

    tk5 = T5Tokenizer.from_pretrained("google/flan-t5-large")
    t5 = T5EncoderModel.from_pretrained("google/flan-t5-large").to(dev).eval()
    mods = list(meta["mods"])
    for v, t in P["tasks"].items():
        seen = t["role"] == "seen"
        for k, ds in (
            (
                "train templates",
                t["train"][:1] + t["train"][-1:] if seen else t["train"][:3] + t["train"][-3:],
            ),
            ("held-out inclusion", t["heldout_inclusion"]),
            ("held-out exclusion", t["heldout_exclusion"]),
            ("abstract", t["abstract"]),
        ):
            items += [dict(task=int(v), role=t["role"], kind=k, desc=d) for d in ds]

    def fill_group(W, grp):
        with torch.no_grad():
            e = tk5(
                [it["desc"] for it in grp],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(dev)
            h = t5(**e).last_hidden_state
            mk = e.attention_mask.unsqueeze(-1)
            c = ((h * mk).sum(1) / mk.sum(1)).float()
            w = net.decode((ddpm(c) * scale + mean.permute(0, 2, 1)).permute(0, 2, 1))
            for m in mods:
                for l in range(meta["layers"]):
                    W[(l, m)].A.data[: len(grp)] = w[m][0][:, l]
                    W[(l, m)].B.data[: len(grp)] = w[m][1][:, l]

else:
    from safetensors.torch import load_file

    items = [
        dict(
            task=x["task"],
            role=P["tasks"][str(x["task"])]["role"],
            kind=x["kind"],
            desc=x.get("desc", ""),
            name=x["name"],
        )
        for x in json.load(open(f"{src}/index.json"))
    ]
    mods = ["down_proj", "gate_proj", "up_proj"]

    def fill(W, j, it):
        sd = load_file(f"{src}/{it['name']}/adapter_model.safetensors")
        for (l, m), w in W.items():
            p = f"base_model.model.model.layers.{l}.mlp.{m}"
            w.A.data[j] = sd[p + ".lora_A.weight"].to(dev)
            w.B.data[j] = sd[p + ".lora_B.weight"].to(dev)


W = attach(model, CH, list(range(28)), mods)
res = []
DUMP = []
for c in range(0, len(items), CH):
    grp = items[c : c + CH]
    if kind == "loragen":
        fill_group(W, grp)
    else:
        for j, it in enumerate(grp):
            fill(W, j, it)
    with torch.no_grad():
        m = torch.cat(
            [
                margins(model, W, Xte[i : i + 100].to(dev), Mte[i : i + 100].to(dev), CH, yn, CH)
                for i in range(0, len(te), 100)
            ],
            1,
        )[: len(grp)]
    DUMP.append((m > 0).cpu().numpy())
    Y = torch.tensor(
        [P["tasks"][str(it["task"])]["bits"] for it in grp], dtype=torch.bool, device=dev
    )[:, cls]
    ba = balanced_acc(m > 0, Y)
    pc = torch.stack([((m > 0) == Y)[:, cls == k].float().mean(1) for k in range(8)], 1)
    for j, it in enumerate(grp):
        res.append(
            {
                **it,
                "bal_acc": float(ba[j]),
                "per_class": pc[j].tolist(),
                "all8": int((pc[j] >= 0.9).all()),
            }
        )
    if c % (CH * 10) == 0:
        print(f"{c + len(grp)}/{len(items)}", flush=True)
json.dump(res, open(out, "w"))
if os.environ.get("EVAL_DUMP"):
    np.savez_compressed(
        os.environ["EVAL_DUMP"],
        pred=np.concatenate(DUMP),
        task=np.array([it["task"] for it in items]),
        role=np.array([it["role"] for it in items]),
        kind=np.array([it["kind"] for it in items]),
        desc=np.array([it.get("desc", it.get("name", "")) for it in items]),
        cls=te.cls.values,
    )
for role in ("seen", "unseen"):
    for k in sorted({r["kind"] for r in res}):
        R_ = [r for r in res if r["role"] == role and r["kind"] == k]
        if R_:
            print(
                f"{role:6s} {k:20s} n={len(R_):4d}  balanced acc "
                f"{np.mean([r['bal_acc'] for r in R_]):5.1f}  per-class "
                f"{100 * np.mean([r['per_class'] for r in R_]):5.1f}  all-8 "
                f"{100 * np.mean([r['all8'] for r in R_]):5.1f}",
                flush=True,
            )
