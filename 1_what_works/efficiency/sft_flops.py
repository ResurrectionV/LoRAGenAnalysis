"""SFT training FLOPs for SNI tasks without retraining.
(1) Measure forward + backward FLOPs of one batch (8 sequences) of Qwen3-1.7B + LoRA (rank 8 on q/v, the T2L adapter
    configuration) at several padded lengths with FlopCounterMode.
(2) For every task rebuild its training batches (first 90% of the train split, batches of 8 padded to the batch maximum) and
    take the mean batch FLOPs by interpolation.
(3) SFT FLOPs of a task = optimiser steps run (done.json of the SFT run) x 2 batches per step x mean batch FLOPs;
    pool collection for LoRAGen / DnD = 20 further single-batch steps. Validation passes are excluded.
usage: sft_flops.py TASKS.txt OUT.json       env: SNI_QV_BANK = SFT run directory with lora/<task>/done.json"""
import glob, json, os, random, sys, numpy as np, pandas as pd, torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
HF_HUB = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")); B = os.environ.get("SNI_QV_BANK", "runs/sni_qv")
MODEL = "Qwen/Qwen3-1.7B"; tasks = open(sys.argv[1]).read().split(); out = sys.argv[2]

def load_split(task, sp):
    f = glob.glob(f"{HF_HUB}/datasets--Lots-of-LoRAs--{task}/snapshots/*/data/{sp}-*.parquet"); return pd.read_parquet(f[0]) if f else None
def lengths(tok, df, max_len=1024):
    """token length of every training row: chat prompt "{definition}\\n\\n{instance}" + answer + EOS"""
    n = []
    for _, r in df.iterrows():
        inp, o = r["input"], list(r["output"])
        td = inp.split("Definition: ")[1].split("\n\nPositive Example")[0] + " Please complete the task without any explanation."
        if len(o) > 1: td += "\nThe answer should be a comma-separated list of possible completions."
        pb = inp.split("Now complete the following example -")[1].split("Input: ")[1].split("\nOutput:")[0]
        p = tok.apply_chat_template([{"role": "user", "content": f"{td}\n\n{pb}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        k = len(tok(p, add_special_tokens=False)["input_ids"]) + len(tok(", ".join(o) + tok.eos_token, add_special_tokens=False)["input_ids"])
        if k <= max_len: n.append(k)
    return n

tok = AutoTokenizer.from_pretrained(MODEL)
# eager attention = plain matmuls: same FLOPs, and the counter's SDPA formula rejects grouped-query shapes
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda()
model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, use_rslora=True, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")); model.train()
Ls = [16, 32, 64, 128, 256, 384, 512, 768, 1024]; fl = []
for L in Ls:
    ids = torch.randint(1000, 5000, (8, L)).cuda()
    with FlopCounterMode(display=False) as f: model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss.backward()
    model.zero_grad(set_to_none=True); fl.append(f.get_total_flops()); print(L, f"{fl[-1]:.3e}", flush=True)
rng = random.Random(42); per = {}
for t in tasks:
    steps = json.load(open(f"{B}/lora/{t}/done.json"))["steps"]; df = load_split(t, "train"); lens = lengths(tok, df.iloc[:int(len(df) * 0.9)])
    rng.shuffle(lens); bf = float(np.mean([np.interp(max(lens[i:i + 8]), Ls, fl) * len(lens[i:i + 8]) / 8 for i in range(0, len(lens), 8)]))
    per[t] = {"steps": steps, "batch_flops": bf, "sft": steps * 2 * bf, "collect": 20 * bf}
json.dump({"lengths": Ls, "batch_flops": fl, "tasks": tasks, "per_task": per}, open(out, "w"), indent=1)
v = [per[t]["sft"] for t in tasks]; print(len(tasks), "tasks | SFT FLOPs total %.3e mean %.3e" % (sum(v), np.mean(v)))
