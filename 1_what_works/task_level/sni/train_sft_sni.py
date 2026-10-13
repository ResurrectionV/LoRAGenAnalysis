"""SNI per-task SFT LoRA + 20 collection snapshots, in the adapter configuration of the 20 task pools.

Usage: train_sft_sni.py --tasks LIST.txt --out SNI_DIR/bank [--shard i/n]
"""

import argparse, json, math, os, random, shutil, sys, time
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sni_common import lol_fn, load_split, chat, MODEL

ADP = "sni"


class DS(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def encode(tok, df, max_len):
    rows, dropped = [], 0
    for _, r in df.iterrows():
        td, pb, ans = lol_fn(r["input"], list(r["output"]))
        pi = tok(chat(tok, td, pb), add_special_tokens=False)["input_ids"]
        ai = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(pi) + len(ai) > max_len:
            dropped += 1
            continue
        rows.append((pi + ai, [-100] * len(pi) + ai))
    return rows, dropped


def collate(batch, pad):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), pad, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, : len(a)] = torch.tensor(a)
        lab[i, : len(b)] = torch.tensor(b)
        att[i, : len(a)] = 1
    return ids, lab, att


@torch.no_grad()
def val_loss(model, dl, dev):
    model.eval()
    tot = n = 0
    for ids, lab, att in dl:
        o = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
        m = (lab != -100).sum().item()
        tot += o.loss.item() * m
        n += m
    model.train()
    return tot / max(n, 1)


def lora_sd(model):
    """PEFT-standard key names: base_model.model.model.layers.N.<blk>.<mod>.lora_A.weight"""
    return {
        k.replace(f".{ADP}", ""): v.detach().to(torch.float32).cpu().contiguous()
        for k, v in model.state_dict().items()
        if "lora_" in k
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)  # <out>/lora/<task>, <out>/collect/<task>/stepNNN
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-freq", type=int, default=100)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--collect", type=int, default=20)
    ap.add_argument("--collect-lr", type=float, default=1e-5)
    a = ap.parse_args()

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev)
    base.config.use_cache = False
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    tasks = [l.strip() for l in open(a.tasks) if l.strip()]
    si, sn = map(int, a.shard.split("/"))
    tasks = tasks[si::sn]
    for ti, task in enumerate(tasks):
        d = os.path.join(a.out, "lora", task)
        cd = os.path.join(a.out, "collect", task)
        if os.path.isfile(f"{d}/done.json"):
            print(f"[{ti+1}/{len(tasks)}] {task} exists, skip", flush=True)
            continue
        t0 = time.time()
        df = load_split(task, "train")
        if df is None or len(df) < 16:
            print(f"[{ti+1}/{len(tasks)}] {task} NOT ENOUGH DATA, skip", flush=True)
            continue
        torch.manual_seed(a.seed)
        random.seed(a.seed)
        np.random.seed(a.seed)
        cut = int(len(df) * 0.9)
        tr_rows, drop_tr = encode(tok, df.iloc[:cut], a.max_len)
        va_rows, _ = encode(tok, df.iloc[cut:], a.max_len)
        if len(tr_rows) < 8 or len(va_rows) < 1:
            print(f"[{ti+1}/{len(tasks)}] {task} TOO FEW ROWS AFTER ENCODING, skip", flush=True)
            continue
        cf = lambda b: collate(b, pad)
        dl = DataLoader(
            DS(tr_rows),
            batch_size=a.bs,
            shuffle=True,
            collate_fn=cf,
            num_workers=0,
            drop_last=False,
        )
        vdl = DataLoader(DS(va_rows), batch_size=16, shuffle=False, collate_fn=cf, num_workers=0)

        model = get_peft_model(base, lcfg, adapter_name=ADP)
        model.train()
        ps = [p for p in model.parameters() if p.requires_grad]
        n_par = sum(p.numel() for p in ps)
        opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)
        total = math.ceil(len(dl) / a.accum) * a.epochs
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * total), total)

        best, bad, step, stop = float("inf"), 0, 0, False
        best_sd = None
        best_step = 0
        for ep in range(a.epochs):
            if stop:
                break
            for i, (ids, lab, att) in enumerate(dl):
                loss = model(
                    input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)
                ).loss
                (loss / a.accum).backward()
                if (i + 1) % a.accum == 0:
                    torch.nn.utils.clip_grad_norm_(ps, 1.0)
                    opt.step()
                    sch.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % a.val_freq == 0 or step == total:
                        v = val_loss(model, vdl, dev)
                        if v < best - 1e-4:
                            best, bad, best_step = v, 0, step
                            best_sd = {
                                k: t.detach().clone()
                                for k, t in model.state_dict().items()
                                if "lora_" in k
                            }
                        else:
                            bad += 1
                            if bad >= a.patience:
                                stop = True
                    if step >= total or stop:
                        break
        if best_sd is None:
            best = val_loss(model, vdl, dev)
            best_step = step
            best_sd = {k: t.detach().clone() for k, t in model.state_dict().items() if "lora_" in k}
        model.load_state_dict(best_sd, strict=False)
        os.makedirs(d, exist_ok=True)
        model.save_pretrained(d, selected_adapters=[ADP])
        sub = os.path.join(d, ADP)
        if os.path.isdir(sub):
            for f in os.listdir(sub):
                os.replace(os.path.join(sub, f), os.path.join(d, f))
            os.rmdir(sub)
        # ---- collection: continue from the selected weights, fresh optimizer, constant small lr, one snapshot per step ----
        n_col = 0
        if a.collect > 0:
            opt2 = torch.optim.AdamW(ps, lr=a.collect_lr, weight_decay=0.0)
            opt.zero_grad(set_to_none=True)
            it = iter(dl)
            while n_col < a.collect:
                try:
                    ids, lab, att = next(it)
                except StopIteration:
                    it = iter(dl)
                    continue
                loss = model(
                    input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)
                ).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
                opt2.step()
                opt2.zero_grad(set_to_none=True)
                sdir = os.path.join(cd, f"step{n_col:03d}")
                os.makedirs(sdir, exist_ok=True)
                save_file(lora_sd(model), os.path.join(sdir, "adapter_model.safetensors"))
                shutil.copy(
                    os.path.join(d, "adapter_config.json"),
                    os.path.join(sdir, "adapter_config.json"),
                )
                n_col += 1
            del opt2
        json.dump(
            dict(
                task=task,
                steps=step,
                best_step=best_step,
                val_loss=best,
                n_train=len(tr_rows),
                n_val=len(va_rows),
                dropped=drop_tr,
                params=n_par,
                collect=n_col,
                total_planned=total,
                sec=round(time.time() - t0, 1),
            ),
            open(f"{d}/done.json", "w"),
            indent=1,
        )
        print(
            f"[{ti+1}/{len(tasks)}] {task:<50} steps={step:<5} best@{best_step:<5} val={best:.4f} "
            f"n={len(tr_rows)} drop={drop_tr} {time.time()-t0:.0f}s",
            flush=True,
        )
        model = model.unload()
        del best_sd, opt, sch
        torch.cuda.empty_cache()
    print("== shard done ==", flush=True)


if __name__ == "__main__":
    main()
