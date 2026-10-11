"""Stage 2 of a task-specific LoRA pool: continue from the stage-1 adapter and keep one adapter per optimiser step
over a window of consecutive steps (the collection protocol of DnD). These adapters are the generators' training data.
The cosine schedule is defined over a long horizon, so the learning rate is almost constant inside the window."""
import argparse, os
import pandas as pd, torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)
from peft import PeftModel
from train_stage1 import SFTDataset, collate


class CollectWindow(TrainerCallback):
    """Save an adapter at every step of [start, start + count), then stop."""

    def __init__(self, start, count, pool_dir):
        self.start, self.count, self.pool = start, count, pool_dir
        os.makedirs(pool_dir, exist_ok=True)

    def on_step_end(self, args, state, control, model=None, **kw):
        s = state.global_step
        if self.start <= s < self.start + self.count and state.is_world_process_zero:
            model.save_pretrained(os.path.join(self.pool, f"step{s:05d}"))
        if s >= self.start + self.count - 1:
            control.should_training_stop = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--train", required=True)
    ap.add_argument("--init-adapter", required=True, help="stage-1 output, <stage1>/final")
    ap.add_argument("--pool", required=True, help="output: <pool>/stepNNNNN/")
    ap.add_argument("--out", required=True, help="trainer work dir")
    ap.add_argument("--cutoff", type=int, default=768)
    ap.add_argument("--per_device", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--horizon-epochs", type=float, default=1.0,
                    help="length of the cosine schedule, not of the run")
    ap.add_argument("--collect-start", type=int, default=201)
    ap.add_argument("--collect-count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    set_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_ds = SFTDataset(pd.read_parquet(a.train), tok, a.cutoff)

    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, a.init_adapter, is_trainable=True)

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.per_device,
        gradient_accumulation_steps=a.accum,
        num_train_epochs=a.horizon_epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.01,
        bf16=True,
        logging_steps=25,
        save_strategy="no",
        dataloader_num_workers=2,
        report_to=[],
        ddp_find_unused_parameters=False,
        seed=a.seed,
        max_grad_norm=1.0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      data_collator=lambda f: collate(f, tok.pad_token_id))
    trainer.add_callback(CollectWindow(a.collect_start, a.collect_count, a.pool))
    trainer.train()


if __name__ == "__main__":
    main()
