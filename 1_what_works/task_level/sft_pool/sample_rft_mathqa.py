"""Rejection-sampled training solutions (RFT) for MathQA.

Usage: sample_rft_mathqa.py SHARD NSHARD MATHQA_DIR OUT_DIR
"""

import json, re, sys, pandas as pd, numpy as np
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

shard, nshard, D, O = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
M = "Qwen/Qwen3-1.7B-Base"
SYS = "Solve the math word problem. Reason step by step, then finish with 'The answer is (X)' where X is the letter of the correct option."


def fmt_opts(o):  # "a ) rs . 400 , b ) rs . 300 , ..." -> one "(A) ..." line per option
    out = []
    for p in re.split(r"\s*,\s*(?=[a-e]\s*\))", o.strip()):
        m = re.match(r"([a-e])\s*\)\s*(.*)", p.strip())
        out.append(f"({m.group(1).upper()}) {m.group(2).strip()}" if m else p)
    return "\n".join(out)


def prompt(x):
    return f"{x['Problem'].strip()}\n\n{fmt_opts(x['options'])}"


def extract(t):
    m = re.findall(r"answer is\s*\(?\s*([A-Ea-e])\s*\)?", t)
    return m[-1].upper() if m else None


tok = AutoTokenizer.from_pretrained(M)
chat = lambda x: tok.apply_chat_template(
    [{"role": "system", "content": SYS}, {"role": "user", "content": prompt(x)}],
    tokenize=False,
    add_generation_prompt=True,
)
tr = json.load(open(f"{D}/train.json"))[shard::nshard]
llm = LLM(model=M, max_model_len=2048, gpu_memory_utilization=0.9, dtype="bfloat16")
outs = llm.generate(
    [chat(x) for x in tr],
    SamplingParams(temperature=0.7, top_p=0.95, n=8, max_tokens=768, seed=shard),
    use_tqdm=False,
)
rows = []
stat = {"problems": len(tr), "with_correct": 0, "kept": 0}
for x, o in zip(tr, outs):
    seen = set()
    for c in o.outputs:
        t = c.text.strip()
        if c.finish_reason == "stop" and extract(t) == x["correct"].upper() and t not in seen:
            seen.add(t)
            rows.append(
                {
                    "system": SYS,
                    "prompt": prompt(x),
                    "response": t,
                    "answer": x["correct"].upper(),
                    "category": x["category"],
                }
            )
    stat["with_correct"] += len(seen) > 0
    stat["kept"] += len(seen)
pd.DataFrame(rows).to_parquet(f"{O}/train_shard{shard}.parquet", index=False)
json.dump(stat, open(f"{O}/stat_shard{shard}.json", "w"))
print(stat, flush=True)
if (
    shard == 0
):  # test rows keep the reference rationale as response; only prompt / answer are used for evaluation
    te = json.load(open(f"{D}/test.json"))
    pd.DataFrame(
        [
            {
                "system": SYS,
                "prompt": prompt(x),
                "response": x["Rationale"],
                "answer": x["correct"].upper(),
                "category": x["category"],
            }
            for x in te
        ]
    ).to_parquet(f"{O}/test.parquet", index=False)
