"""KodCode-V1 -> 12 task datasets, one per subset. Problems are split 80/10/10 at the seed-problem level (seed 42), so the
three styles of one problem (instruct / complete / online-judge) never cross splits.
Writes dataset/<task>/{train,validation,test}.parquet (raw rows) and sft/<task>/{train,test}.parquet
(system / prompt / response / answer; train capped at 60,000 rows, test at 1,000)."""
import glob, os, sys, numpy as np, pandas as pd
RAW_DIR, DATA_DIR = sys.argv[1], sys.argv[2]          # KodCode-V1 parquet files; output root
SYS = "You are a professional Python software engineer. Return only Python code."
CAP_TRAIN, CAP_TEST = 60000, 1000
COLS = ["version", "style", "subset", "question_id", "question", "solution", "test", "test_info"]
df = pd.concat([pd.read_parquet(f, columns=COLS) for f in sorted(glob.glob(f"{RAW_DIR}/*.parquet"))], ignore_index=True)
df["seed_id"] = df.question_id.str.replace(r"_(I|C|OJ)$", "", regex=True)

def to_sft(d):
    p = d.question.astype(str).str.strip(); r = d.solution.astype(str).str.strip()
    o = pd.DataFrame({"system": SYS, "prompt": list(p), "response": list(r), "answer": list(r)})
    return o[o.response.str.len() > 0].reset_index(drop=True)

for sub, g in df.groupby("subset"):
    name = "kodcode_" + sub.lower()
    seeds = np.array(sorted(g.seed_id.unique())); rng = np.random.RandomState(42); rng.shuffle(seeds)
    n = len(seeds); a, b = int(n * 0.8), int(n * 0.9)
    S = {"train": set(seeds[:a]), "validation": set(seeds[a:b]), "test": set(seeds[b:])}
    parts = {k: g[g.seed_id.isin(v)].sample(frac=1.0, random_state=42).reset_index(drop=True) for k, v in S.items()}
    assert not (set(parts["train"].seed_id) & set(parts["test"].seed_id))
    dd, sd = f"{DATA_DIR}/dataset/{name}", f"{DATA_DIR}/sft/{name}"; os.makedirs(dd, exist_ok=True); os.makedirs(sd, exist_ok=True)
    for k, x in parts.items(): x.to_parquet(f"{dd}/{k}.parquet", index=False)
    tr, te = parts["train"], parts["test"]
    tr = tr.sample(CAP_TRAIN, random_state=42) if len(tr) > CAP_TRAIN else tr
    te = te.sample(CAP_TEST, random_state=42) if len(te) > CAP_TEST else te
    to_sft(tr).to_parquet(f"{sd}/train.parquet", index=False); to_sft(te).to_parquet(f"{sd}/test.parquet", index=False)
    print(f"{name:<24} train {len(tr):>6} test {len(te):>5}", flush=True)
