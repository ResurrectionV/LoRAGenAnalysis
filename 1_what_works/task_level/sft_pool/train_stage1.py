"""Stage 1 of a task-specific LoRA pool: train one LoRA on the task's SFT rows until convergence.
The final adapter is the starting point of stage 2 (train_stage2.py) and the SFT row of the task-level tables.
Loss is computed on the response only; system + user prompt are masked."""
import argparse, os, pandas as pd, torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)
from peft import LoraConfig, get_peft_model

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class SFTDataset(Dataset):
    """Row = chat-template(system, user) as unscored prefix + response + EOS as target."""

    def __init__(self, df, tok, cutoff):
        self.df, self.tok, self.cutoff = df.reset_index(drop=True), tok, cutoff

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        prefix = self.tok.apply_chat_template(
            [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}],
            tokenize=True, add_generation_prompt=True)
        resp = self.tok(r["response"] + self.tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (prefix + resp)[: self.cutoff]
        labels = ([-100] * len(prefix) + resp)[: self.cutoff]
        return {"input_ids": ids, "labels": labels}


def collate(feats, pad_id):
    n = max(len(f["input_ids"]) for f in feats)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for f in feats:
        k = n - len(f["input_ids"])
        out["input_ids"].append(f["input_ids"] + [pad_id] * k)
        out["labels"].append(f["labels"] + [-100] * k)
        out["attention_mask"].append([1] * len(f["input_ids"]) + [0] * k)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


class SaveAtFractions(TrainerCallback):
    """Save the adapter at fixed fractions of the training run."""

    def __init__(self, fracs, out_dir):
        self.fracs, self.out_dir, self.done, self.targets = fracs, out_dir, set(), {}

    def on_train_begin(self, args, state, control, **kw):
        self.targets = {max(1, round(f * state.max_steps)): f for f in self.fracs}

    def on_step_end(self, args, state, control, model=None, **kw):
        f = self.targets.get(state.global_step)
        if f is None or state.global_step in self.done:
            return
        self.done.add(state.global_step)
        if state.is_world_process_zero:
            model.save_pretrained(os.path.join(self.out_dir, f"frac{int(f * 100):03d}_step{state.global_step}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--train", required=True, help="parquet with columns system / prompt / response")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fracs", default="0.30,0.60,1.00")
    ap.add_argument("--cutoff", type=int, default=768)
    ap.add_argument("--per_device", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n_eval", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tr = pd.read_parquet(a.train)
    te = pd.read_parquet(a.test)
    te = te.sample(min(a.n_eval, len(te)), random_state=0)
    train_ds, eval_ds = SFTDataset(tr, tok, a.cutoff), SFTDataset(te, tok, a.cutoff)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             task_type="CAUSAL_LM", target_modules=MODULES))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.per_device,
        per_device_eval_batch_size=a.per_device,
        gradient_accumulation_steps=a.accum,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.01,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="no",
        dataloader_num_workers=2,
        report_to=[],
        ddp_find_unused_parameters=False,
        seed=a.seed,
        max_grad_norm=1.0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=lambda f: collate(f, tok.pad_token_id))
    trainer.add_callback(SaveAtFractions([float(x) for x in a.fracs.split(",")], a.out))
    trainer.train()
    model.save_pretrained(os.path.join(a.out, "final"))
    tok.save_pretrained(os.path.join(a.out, "final"))


if __name__ == "__main__":
    main()
