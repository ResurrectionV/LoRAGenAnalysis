"""DnD (Drag-and-Drop LLMs) trained on our LoRA pools, with the upstream model classes (HyperConvDecoderModel_FullCond + HyperConvDecoder) used unchanged."""

from __future__ import annotations
import argparse, glob, json, os, random, sys, time
from pathlib import Path

import torch
import numpy as np
from accelerate import Accelerator
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
import safetensors.torch as sft

sys.path.insert(0, os.environ.get("DND_REPO", "Drag-and-Drop-LLMs"))  # upstream repo
from workspace.dnd.model.decoderonly import HyperConvDecoderModel_FullCond as Model
from dnd_port.lora_tokenizer import get_tokenizer, TOKEN_H, TOKEN_W

EXTRACTOR = os.environ.get("DND_EXTRACTOR", "sentence-transformers/all-MiniLM-L12-v2")
NUM_TEXTS = 128
MAX_TEXT_LEN = 384  # upstream max_text_length
HID = 384  # MiniLM-L12 hidden size


def build_features(T: int, h: int = TOKEN_H, w: int = TOKEN_W, max_len: int = MAX_TEXT_LEN):
    """Cascade shapes: the upstream progression, ending at our (T, h, w)."""
    return [
        (NUM_TEXTS, max_len, HID),
        (NUM_TEXTS, 200, 300),
        (NUM_TEXTS, 100, 300),
        (256, 64, 256),
        (512, 32, 256),
        (1024, h, w),
        (1024, h, w),
        (2048, h, w),
        (T, h, w),
    ]


def lora_tokens(path, tk):
    sd = sft.load_file(path, device="cpu")
    tok, _ = tk.tokenize(
        {
            k: v
            for k, v in sd.items()
            if k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")
        }
    )
    return tok.masked_fill(~tk.valid_mask, float("nan"))  # upstream marks padding with NaN


class MultiPoolDataset(Dataset):
    """Several (pool, prompts) pairs; an adapter is conditioned on 128 random prompts of its own task."""

    def __init__(self, specs, tok_lora, tok_text, max_len=MAX_TEXT_LEN, epoch_iters=10**9, seed=0):
        self.items, self.prompts = [], []  # (adapter path, task index)
        for ti, (paths, prompts) in enumerate(specs):
            assert paths
            self.items += [(x, ti) for x in paths]
            self.prompts.append(prompts)
        self.paths = [p for p, _ in self.items]
        self.tk, self.tt, self.max_len = tok_lora, tok_text, max_len
        self.epoch_iters, self.rng = epoch_iters, random.Random(seed)

    def __len__(self):
        return self.epoch_iters

    def __getitem__(self, i):
        path, ti = self.items[i % len(self.items)]
        pr = self.prompts[ti]
        txt = [pr[self.rng.randrange(len(pr))] for _ in range(NUM_TEXTS)]
        enc = self.tt(
            txt, padding="max_length", truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        return lora_tokens(path, self.tk), enc["input_ids"], enc["attention_mask"]


def criterion_weight_from_pool(paths, tk, cap=60):
    """Per-token loss weight = std over pool members, as upstream workspace/datasets/criterion_weight_for_*.py."""
    use = paths[:cap]
    mean, n = None, 0
    for p in use:
        t = lora_tokens(p, tk)
        mean = t if mean is None else (mean * n + t) / (n + 1)
        n += 1
    var, n = None, 0
    for p in use:
        t = torch.square(lora_tokens(p, tk) - mean)
        var = t if var is None else (var * n + t) / (n + 1)
        n += 1
    std = torch.sqrt(var)
    total = torch.sum(torch.where(std.isnan(), 0, 1))
    w = std / std.abs().nansum()
    return (torch.nanmean(w, dim=[-1, -2]) * total).flatten().float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument(
        "--task", action="append", default=[], help="pool_dir:prompts.parquet:column, repeatable"
    )
    ap.add_argument(
        "--sni_bank",
        default="",
        help="alternative: one LoRA per task, <bank>/lora/<task>/ + <bank>/prompts_by_task.parquet",
    )
    ap.add_argument("--sni_split", default="", help="task list for --sni_bank")
    ap.add_argument("--tokenizer_variant", default="")
    ap.add_argument("--max_text_len", type=int, default=MAX_TEXT_LEN)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--total_steps", type=int, default=8000)
    ap.add_argument(
        "--epochs", type=int, default=0, help="if > 0: train for this many passes over the adapters"
    )
    ap.add_argument(
        "--val_every",
        type=int,
        default=0,
        help="if > 0: reconstruction loss on held-out condition batches every this many steps; "
        "the best checkpoint is written to dndfull_best.pt",
    )
    ap.add_argument("--val_batches", type=int, default=10, help="held-out batches per task")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--noise_enhance", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--init", default="", help="checkpoint to continue from (model weights only)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    acc = Accelerator(mixed_precision="bf16")
    MAIN = acc.is_main_process
    out = Path(a.out)
    if MAIN:
        out.mkdir(parents=True, exist_ok=True)
    acc.wait_for_everyone()
    dev = acc.device

    tk = get_tokenizer(a.base, a.tokenizer_variant)
    T, H = tk.total_tokens, tk.token_h

    import pandas as pd

    tt = AutoTokenizer.from_pretrained(EXTRACTOR)
    specs = []
    if a.sni_bank:
        want = {l.strip() for l in open(a.sni_split) if l.strip()}
        pr = pd.read_parquet(f"{a.sni_bank}/prompts_by_task.parquet")
        for t, g in sorted(pr.groupby("task")):
            f = f"{a.sni_bank}/lora/{t}/adapter_model.safetensors"
            if t in want and os.path.isfile(f):
                specs.append(([f], g["prompt"].tolist()))
    for t in a.task:
        pool, pq, col = t.split(":")
        specs.append(
            (
                sorted(glob.glob(f"{pool}/*/adapter_model.safetensors")),
                pd.read_parquet(pq)[col].dropna().astype(str).tolist(),
            )
        )
    # held-out condition batches: the last 10% of every task's prompts are never drawn in training
    val = []
    if a.val_every:
        vr = random.Random(1234)
        for ti, (paths, prompts) in enumerate(specs):
            nv = len(prompts) // 10
            if nv < 1:
                continue
            held, specs[ti] = prompts[-nv:], (paths, prompts[:-nv])
            for b in range(a.val_batches):
                val.append(
                    (
                        paths[b * len(paths) // a.val_batches],
                        [held[vr.randrange(nv)] for _ in range(NUM_TEXTS)],
                    )
                )
    ds = MultiPoolDataset(specs, tk, tt, a.max_text_len, seed=a.seed)
    MAIN and print(
        f"T={T} grid=({H},{TOKEN_W}) | {len(specs)} tasks, {len(ds.paths)} adapters", flush=True
    )

    cwf = out / "criterion_weight.pt"
    if cwf.is_file():
        cw = torch.load(cwf, weights_only=True)
    else:
        cw = criterion_weight_from_pool(ds.paths, tk)
        torch.save(cw, cwf)

    feats = build_features(T, H, TOKEN_W, a.max_text_len)
    model = Model(
        config={"features": feats, "condition_dim": tuple(feats[0]), "kernel_size": 9},
        criterion_weight=cw.view(1, -1, 1, 1),
        extractor_type="BERT",
        extra_condition_module=AutoModel.from_pretrained(EXTRACTOR),
        freeze_extra_condition=True,
    )
    if a.init:
        model.load_state_dict(
            torch.load(a.init, map_location="cpu", weights_only=False)["model"], strict=False
        )
    params = [p for p in model.parameters() if p.requires_grad]
    MAIN and print(f"trainable parameters {sum(p.numel() for p in params) / 1e6:.1f} M", flush=True)

    from bitsandbytes.optim import AdamW8bit  # upstream optimiser

    opt = AdamW8bit(params=params, lr=a.lr, weight_decay=a.wd)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)))

    dl = DataLoader(
        ds,
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=a.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    model, opt, dl = acc.prepare(model, opt, dl)
    if a.epochs:
        a.total_steps = a.epochs * -(-len(ds.paths) // (a.batch_size * acc.num_processes))
        MAIN and print(f"{a.epochs} epochs = {a.total_steps} steps", flush=True)

    def blob(step):
        return {
            "model": acc.unwrap_model(model).state_dict(),
            "step": step,
            "features": feats,
            "token_h": H,
            "T": T,
        }

    @torch.no_grad()
    def validate():
        m = acc.unwrap_model(model)
        m.eval()
        tot = 0.0
        for path, txt in val:
            tok = lora_tokens(path, tk).unsqueeze(0).to(dev)
            enc = tt(
                txt,
                padding="max_length",
                truncation=True,
                max_length=a.max_text_len,
                return_tensors="pt",
            )
            cond = {
                "input_ids": enc["input_ids"].unsqueeze(0).to(dev),
                "attention_mask": enc["attention_mask"].unsqueeze(0).to(dev),
            }
            with acc.autocast():
                tot += m(
                    source=None,
                    mask=~torch.isnan(tok),
                    condition=cond,
                    target=torch.nan_to_num(tok, nan=0.0),
                    noise_enhance=0.0,
                ).item()
        m.train()
        return tot / len(val)

    best = float("inf")
    if MAIN:
        json.dump({k: str(v) for k, v in vars(a).items()}, open(out / "args.json", "w"), indent=1)

    model.train()
    step = 0
    t0 = time.time()
    run = 0.0
    for tok, cid, cmask in dl:
        tok = tok.to(dev, non_blocking=True)
        cond = {"input_ids": cid.to(dev), "attention_mask": cmask.to(dev)}
        mask = ~torch.isnan(tok)
        tok = torch.nan_to_num(tok, nan=0.0)
        opt.zero_grad(set_to_none=True)
        with acc.autocast():
            loss = model(
                source=None, mask=mask, condition=cond, target=tok, noise_enhance=a.noise_enhance
            )
        acc.backward(loss)
        if acc.sync_gradients:
            acc.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sch.step()
        step += 1
        run += loss.item()
        if step % a.log_every == 0 and MAIN:
            print(
                f"  step {step:>6d}/{a.total_steps}  loss={run / a.log_every:.5f}  "
                f"{(time.time() - t0) / a.log_every * 1000:6.1f} ms/step",
                flush=True,
            )
            run = 0.0
            t0 = time.time()
        if val and MAIN and (step % a.val_every == 0 or step >= a.total_steps):
            v = validate()
            print(f"  step {step:>6d}  val={v:.5f}" + ("  *" if v < best else ""), flush=True)
            if v < best:
                best = v
                torch.save({**blob(step), "val_loss": v}, out / "dndfull_best.pt")
        if (step % a.save_every == 0 or step >= a.total_steps) and MAIN:
            torch.save(blob(step), out / f"dndfull_step{step:06d}.pt")
        if step >= a.total_steps:
            break
    MAIN and print("done", flush=True)


if __name__ == "__main__":
    main()
