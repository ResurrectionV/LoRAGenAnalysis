"""Stacked LoRA: K task adapters on one frozen Qwen3-1.7B, trained / evaluated in the same forward pass.

Usage: stack.py --tasks 3,12,... | all  --layers 0-27 [--modules gate_proj,up_proj,down_proj] --out DIR [--epochs 1 --b 4 --chunk 64 --collect 20]
"""

import argparse, json, math, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.environ.get("DBP_DIR", "runs/dbpedia")
MODEL = "Qwen/Qwen3-1.7B"
CLASSES = ["Animal", "Plant", "Album", "Film", "Artist", "Athlete", "Building", "NaturalPlace"]
bits = lambda v: [(v >> i) & 1 for i in range(8)]  # bit i <-> CLASSES[i]


class StackedLoRA(nn.Module):
    def __init__(self, lin, K, r, scale, gen):
        super().__init__()
        self.lin, self.K, self.scale, self.b = lin, K, scale, 1
        A = torch.empty(r, lin.in_features).uniform_(-1, 1, generator=gen) / math.sqrt(
            lin.in_features
        )  # kaiming-uniform(a=sqrt(5)) bound = 1/sqrt(fan_in)
        self.A = nn.Parameter(A.unsqueeze(0).repeat(K, 1, 1))
        self.B = nn.Parameter(torch.zeros(K, lin.out_features, r))
        self.sl = slice(0, K)

    def forward(self, x):
        out = self.lin(x)
        n, T, d = x.shape
        A, B = self.A[self.sl], self.B[self.sl]
        k = A.shape[0]
        h = torch.bmm(x.reshape(k, n // k * T, d).to(A.dtype), A.transpose(1, 2))
        return out + self.scale * torch.bmm(h, B.transpose(1, 2)).reshape(n, T, -1).to(out.dtype)


def attach(model, K, layers, modules, r=8, alpha=16, seed=42):
    gen = torch.Generator().manual_seed(seed)
    W = {}
    for l in layers:
        for m in modules:
            parent = (
                model.model.layers[l].mlp
                if m in ("gate_proj", "up_proj", "down_proj")
                else model.model.layers[l].self_attn
            )
            w = StackedLoRA(getattr(parent, m), K, r, alpha / r, gen).to(model.device)
            setattr(parent, m, w)
            W[(l, m)] = w
    return W


def set_slice(W, s):
    for w in W.values():
        w.sl = s


def encode(tok, texts, max_tok=160):
    P = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Text: {t}\nAnswer:"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in texts
    ]
    tok.padding_side = "left"
    e = tok(
        P,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_tok,
        add_special_tokens=False,
    )
    return e["input_ids"], e["attention_mask"]


def margins(model, W, ids, att, K, yn, chunk):
    """yes-minus-no logit at the last position for every (task, row): [K, n]"""
    out = []
    for c in range(0, K, chunk):
        k = min(chunk, K - c)
        set_slice(W, slice(c, c + k))
        lg = model.lm_head(
            model.model(
                input_ids=ids.repeat(k, 1), attention_mask=att.repeat(k, 1)
            ).last_hidden_state[:, -1, :]
        ).float()  # head on the last position only
        out.append((lg[:, yn[0]] - lg[:, yn[1]]).reshape(k, -1))
    return torch.cat(out)


def balanced_acc(pred, y):  # pred, y: [K, n] bool
    tp = (pred & y).sum(1) / y.sum(1).clamp(min=1)
    tn = (~pred & ~y).sum(1) / (~y).sum(1).clamp(min=1)
    return 100 * (tp + tn) / 2


def save_adapters(W, tasks, out, r=8, alpha=16):
    from safetensors.torch import save_file

    mods = sorted({m for _, m in W})
    cfg = dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        base_model_name_or_path=MODEL,
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=mods,
        layers_to_transform=sorted({l for l, _ in W}),
        bias="none",
        inference_mode=True,
    )
    for k, v in enumerate(tasks):
        d = f"{out}/lora/t{v:03d}"
        os.makedirs(d, exist_ok=True)
        sd = {}
        for (l, m), w in W.items():
            block = "mlp" if m in ("gate_proj", "up_proj", "down_proj") else "self_attn"
            p = f"base_model.model.model.layers.{l}.{block}.{m}"
            sd[p + ".lora_A.weight"] = w.A[k].detach().float().cpu().contiguous()
            sd[p + ".lora_B.weight"] = w.B[k].detach().float().cpu().contiguous()
        save_file(sd, d + "/adapter_model.safetensors")
        json.dump(cfg, open(d + "/adapter_config.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--layers", default="0-27")
    ap.add_argument("--modules", default="gate_proj,up_proj,down_proj")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--b", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--collect", type=int, default=0)
    a = ap.parse_args()
    tasks = list(range(1, 255)) if a.tasks == "all" else [int(x) for x in a.tasks.split(",")]
    si, sn = map(int, a.shard.split("/"))
    tasks = tasks[si::sn]
    K = len(tasks)
    lo, hi = map(int, a.layers.split("-"))
    layers = list(range(lo, hi + 1))
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    yn = [
        tok.encode("yes", add_special_tokens=False)[0],
        tok.encode("no", add_special_tokens=False)[0],
    ]
    tr, te = pd.read_parquet(f"{ROOT}/texts/train.parquet"), pd.read_parquet(
        f"{ROOT}/texts/test.parquet"
    )
    Xtr, Mtr = encode(tok, tr.text.tolist())
    Xte, Mte = encode(tok, te.text.tolist())
    V = torch.tensor([bits(v) for v in tasks], dtype=torch.bool, device=dev)
    Ytr = V[:, torch.tensor(tr.cls.values, device=dev)]
    Yte = V[:, torch.tensor(te.cls.values, device=dev)]  # [K, n]

    @torch.no_grad()
    def evaluate():
        model.eval()
        m = torch.cat(
            [
                margins(
                    model, W, Xte[i : i + 100].to(dev), Mte[i : i + 100].to(dev), K, yn, a.chunk
                )
                for i in range(0, len(te), 100)
            ],
            1,
        )
        model.train()
        return m

    W = {}
    base = None
    with torch.no_grad():  # base model without adapter (same for every task up to the labels)
        lg = torch.cat(
            [
                model(input_ids=Xte[i : i + 100].to(dev), attention_mask=Mte[i : i + 100].to(dev))
                .logits[:, -1, :]
                .float()
                for i in range(0, len(te), 100)
            ]
        )
        base = balanced_acc(((lg[:, yn[0]] - lg[:, yn[1]]) > 0).unsqueeze(0).expand(K, -1), Yte)
        print(
            f"base: balanced acc {base.mean():.1f} | yes rate "
            f"{100 * float((lg[:, yn[0]] > lg[:, yn[1]]).float().mean()):.1f}%",
            flush=True,
        )
    W = attach(model, K, layers, a.modules.split(","), seed=a.seed)
    ps = [p for w in W.values() for p in (w.A, w.B)]
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)
    steps = int(a.epochs * len(tr) / a.b)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda t: min(1.0, (t + 1) / max(1, int(0.1 * steps)))
        * 0.5
        * (1 + math.cos(math.pi * min(1.0, t / steps))),
    )
    print(
        f"K={K} tasks | layers {a.layers} | modules {a.modules} | "
        f"{sum(p[0].numel() for p in ps) / 1e6:.2f}M params per task | {steps} steps x {a.b} "
        f"rows per task",
        flush=True,
    )
    g = torch.Generator().manual_seed(a.seed)
    Yc = Ytr.cpu()
    POS = [torch.nonzero(Yc[k]).flatten() for k in range(K)]
    NEG = [torch.nonzero(~Yc[k]).flatten() for k in range(K)]

    def draw(
        g,
    ):  # [K, b] row indices: half positives, half negatives of each task (class-balanced training, see header)
        return torch.stack(
            [
                torch.cat(
                    [
                        POS[k][torch.randint(len(POS[k]), (a.b // 2,), generator=g)],
                        NEG[k][torch.randint(len(NEG[k]), (a.b - a.b // 2,), generator=g)],
                    ]
                )
                for k in range(K)
            ]
        )

    t0 = time.time()
    model.train()
    for s in range(steps):
        idx = draw(g)
        tot = 0.0
        for c in range(0, K, a.chunk):
            k = min(a.chunk, K - c)
            set_slice(W, slice(c, c + k))
            ii = idx[c : c + k].reshape(-1)
            lg = (
                model(input_ids=Xtr[ii].to(dev), attention_mask=Mtr[ii].to(dev))
                .logits[:, -1, :]
                .float()
            )
            y = Ytr[c : c + k].gather(1, idx[c : c + k].to(dev))
            ce = F.cross_entropy(lg, torch.where(y.reshape(-1), yn[0], yn[1]), reduction="none")
            loss = ce.sum() / a.b
            loss.backward()
            tot += loss.item()
        gn = torch.sqrt(sum((p.grad.float() ** 2).flatten(1).sum(1) for p in ps))
        sc = (1.0 / gn.clamp(min=1.0)).view(-1, 1, 1)  # per-task clipping at 1.0
        for p in ps:
            p.grad.mul_(sc.to(p.grad.dtype))
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % 50 == 0 or s + 1 == steps:
            print(
                f"  step {s + 1}/{steps} loss/task {tot / K:.4f} {time.time() - t0:.0f}s",
                flush=True,
            )
    m = evaluate()
    ba = balanced_acc(m > 0, Yte)
    cls = torch.tensor(te.cls.values, device=dev)
    per_bit = torch.stack(
        [((m > 0) == Yte)[:, cls == c].float().mean(1) for c in range(8)], 1
    )  # [K, 8] accuracy on the texts of each class
    print(
        f"LoRA: balanced acc mean {ba.mean():.1f} min {ba.min():.1f} | tasks >= 95: "
        f"{int((ba >= 95).sum())}/{K} | per-class acc {100 * per_bit.mean():.1f} | all 8 classes "
        f">= 90%: {int((per_bit >= 0.9).all(1).sum())}/{K} | {time.time() - t0:.0f}s",
        flush=True,
    )
    os.makedirs(a.out, exist_ok=True)
    json.dump(
        {
            "tasks": tasks,
            "layers": a.layers,
            "modules": a.modules,
            "base_bal_acc": base.tolist(),
            "bal_acc": ba.tolist(),
            "per_class_acc": per_bit.tolist(),
            "train_sec": time.time() - t0,
        },
        open(f"{a.out}/sft_eval.json", "w"),
    )
    if not a.no_save:
        save_adapters(W, tasks, a.out)
    if (
        a.collect
    ):  # pool for LoRAGen: continue from the final weights with a fresh optimizer at constant lr 1e-5, keep the adapters after every step
        opt2 = torch.optim.AdamW(ps, lr=1e-5, weight_decay=0.0)
        os.makedirs(f"{a.out}/collect", exist_ok=True)
        g2 = torch.Generator().manual_seed(a.seed + 1)
        for n in range(a.collect):
            idx = draw(g2)
            for c in range(0, K, a.chunk):
                k = min(a.chunk, K - c)
                set_slice(W, slice(c, c + k))
                ii = idx[c : c + k].reshape(-1)
                lg = (
                    model(input_ids=Xtr[ii].to(dev), attention_mask=Mtr[ii].to(dev))
                    .logits[:, -1, :]
                    .float()
                )
                y = Ytr[c : c + k].gather(1, idx[c : c + k].to(dev)).reshape(-1)
                (
                    F.cross_entropy(lg, torch.where(y, yn[0], yn[1]), reduction="sum") / a.b
                ).backward()
            gn = torch.sqrt(sum((p.grad.float() ** 2).flatten(1).sum(1) for p in ps))
            sc = (1.0 / gn.clamp(min=1.0)).view(-1, 1, 1)
            for p in ps:
                p.grad.mul_(sc.to(p.grad.dtype))
            opt2.step()
            opt2.zero_grad(set_to_none=True)
            torch.save(
                {
                    "tasks": tasks,
                    "w": {
                        f"{l}.{m}": (w.A.detach().float().cpu(), w.B.detach().float().cpu())
                        for (l, m), w in W.items()
                    },
                },
                f"{a.out}/collect/step{n:03d}.shard{si}.pt",
            )
        print(f"collected {a.collect} steps", flush=True)
