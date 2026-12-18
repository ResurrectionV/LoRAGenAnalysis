"""T2L training rows for the 20 tasks: up to CAP SFT rows per task, each paired with one of the task's 30 training descriptions drawn at random."""

import json, os, random, sys, pandas as pd
from transformers import AutoTokenizer

DATA_DIR = os.environ.get("DATA_DIR", "data")
POOLS_JSON = os.environ.get("POOLS_JSON", "../pools.json")
PROMPTS_JSON = os.environ.get("PROMPTS_JSON", "../task_descriptions.json")
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-1.7B-Base")
out = sys.argv[1]
cap = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
pools = json.load(open(POOLS_JSON))
P = json.load(open(PROMPTS_JSON))
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
rng = random.Random(0)
n_tot = 0
with open(out, "w") as f:
    for p in pools:
        t = p["dataset"]
        df = pd.read_parquet(f"{DATA_DIR}/sft/{t}/train.parquet")
        df = df.sample(min(cap, len(df)), random_state=0)
        descs = P[t]["train"]
        for _, r in df.iterrows():
            pr = tok.apply_chat_template(
                [
                    {"role": "system", "content": r["system"]},
                    {"role": "user", "content": r["prompt"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            f.write(
                json.dumps(
                    {
                        "task_id": t,
                        "description": rng.choice(descs),
                        "prompt": pr,
                        "completion": str(r["response"]),
                    }
                )
                + "\n"
            )
            n_tot += 1
        print(f"  {t}: {len(df)} rows", flush=True)
print("wrote", n_tot, "->", out)
