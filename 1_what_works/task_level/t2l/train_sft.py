"""T2L, SFT-loss training (multi-task, LoRA on all seven linear modules).

Usage: train_sft.py --config config_t2l_m.yaml --base Qwen/Qwen3-1.7B-Base --jsonl train.jsonl --out CKPT_DIR
"""

from __future__ import annotations
import argparse, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t2l import TextEncoder, build_t2l, attach_generated_lora, lora_target_dims
from t2l.data import TaskSFTDataset, collate_sft, TaskBatchSampler
from t2l.lora_target import ALL_LINEAR_MODULES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--base", type=str, required=True)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target_modules", nargs="+", default=list(ALL_LINEAR_MODULES))
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--text_encoder", default="Alibaba-NLP/gte-large-en-v1.5")
    ap.add_argument("--task_weighting", default="sqrt", choices=["sqrt", "uniform", "proportional"])
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--init", default="", help="checkpoint to continue from (hypernet weights only)"
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.max_steps is not None:
        cfg["total_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["lr"] = args.lr
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16).to(device)
    base.config.use_cache = False
    base.eval()
    for p in base.parameters():
        p.requires_grad = False

    module_dims = lora_target_dims(base, args.target_modules)
    num_layers = base.config.num_hidden_layers
    text_enc = TextEncoder(args.text_encoder).to(device)
    hypernet = build_t2l(
        cfg["variant"],
        d_text=text_enc.d_text,
        num_layers=num_layers,
        module_dims=module_dims,
        lora_rank=args.lora_rank,
    ).to(device)
    print(
        f"T2L-{cfg['variant']} params = {sum(p.numel() for p in hypernet.parameters()):,} | "
        f"target adapter params = {hypernet.num_target_params():,}",
        flush=True,
    )
    scaling = args.lora_alpha / args.lora_rank

    # placeholder zero-LoRA wrappers; their A, B are overwritten with generated weights at every step
    zero_init = {
        (l, m): (
            torch.zeros(args.lora_rank, d_in, device=device, dtype=torch.bfloat16),
            torch.zeros(d_out, args.lora_rank, device=device, dtype=torch.bfloat16),
        )
        for (m, (d_in, d_out)) in module_dims.items()
        for l in range(num_layers)
    }
    wrappers = attach_generated_lora(
        base, zero_init, target_modules=args.target_modules, scaling=scaling
    )

    ds = TaskSFTDataset(args.jsonl, tokenizer=tok, max_length=cfg.get("max_length", 640))
    sampler = TaskBatchSampler(
        ds.task_ids, batch_size=cfg["batch_size"], weighting=args.task_weighting, seed=args.seed
    )
    print(
        f"{len(ds)} rows | batch_size={cfg['batch_size']} | weighting={args.task_weighting} | "
        f"{sampler.describe()}",
        flush=True,
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=cfg.get("num_workers", 2),
        collate_fn=lambda b: collate_sft(b, pad_id=tok.pad_token_id),
    )

    if args.init:
        hypernet.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=False)["model"]
        )
    else:
        # generated adapter is a no-op at init (B = 0, A at LoRA scale)
        probe = text_enc.encode(sorted({r["description"] for r in ds.rows})[:64])
        hypernet.lora_init_calibrate(probe)

    opt = torch.optim.AdamW(hypernet.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    warmup = int(cfg.get("warmup", 0))

    def lr_at(t):  # linear warm-up, then cosine
        if warmup and t < warmup:
            return (t + 1) / warmup
        p_ = (t - warmup) / max(1, cfg["total_steps"] - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(p_, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    layer_idx_all = torch.arange(num_layers, device=device)

    def save(tag: str):
        torch.save(
            {
                "model": hypernet.state_dict(),
                "step": step,
                "cfg": cfg,
                "module_dims": module_dims,
                "num_layers": num_layers,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "target_modules": list(args.target_modules),
                "base": args.base,
                "text_encoder": args.text_encoder,
            },
            args.out / tag,
        )

    step, epoch, t0 = 0, 0, time.perf_counter()
    loss_acc, loss_n = 0.0, 0
    while step < cfg["total_steps"]:
        sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            assert (
                len(set(batch["task_id"])) == 1
            )  # one task, hence one generated LoRA, per forward
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attn = batch["attention_mask"].to(device)
            if (labels != -100).sum() == 0:
                continue

            # the description of row 0 conditions this step
            t_emb = text_enc.encode(batch["description"][:1]).to(hypernet.device)[0]
            x = t_emb.unsqueeze(0).expand(num_layers, -1)
            generated = {}
            for m in module_dims:  # all layers of one module in a single hypernet call
                A, Bm = hypernet(x, layer_idx_all, m)  # [L, r, d_in], [L, d_out, r]
                A, Bm = A.to(torch.bfloat16), Bm.to(torch.bfloat16)
                for l in range(num_layers):
                    generated[(l, m)] = (A[l], Bm[l])
            for k, w in wrappers.items():
                w.set_AB(*generated[k])

            logits = base(input_ids=input_ids, attention_mask=attn).logits
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(hypernet.parameters(), cfg.get("clip", 1.0))
            opt.step()
            sched.step()

            step += 1
            loss_acc += loss.item()
            loss_n += 1
            if step % cfg.get("log_every", 25) == 0:
                el = time.perf_counter() - t0
                print(
                    f"  step {step:>6d}/{cfg['total_steps']}  "
                    f"loss={loss_acc / max(loss_n, 1):.4f}  "
                    f"gnorm={float(gn):.2f}  lr={sched.get_last_lr()[0]:.2e}  ({step / el:.2f} "
                    f"it/s)",
                    flush=True,
                )
                loss_acc, loss_n = 0.0, 0
            if step % cfg.get("save_every", 1000) == 0:
                save(f"t2l_step{step:06d}.pt")
            if step >= cfg["total_steps"]:
                break

    save("t2l_final.pt")
    print(f"wrote {args.out}/t2l_final.pt", flush=True)


if __name__ == "__main__":
    main()
