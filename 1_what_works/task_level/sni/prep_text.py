"""Text-side preparation for the SNI-trained generators (CPU).
 prep/sni_prompts.json     {task: {"train": descriptions 1-20, "test": descriptions 21-30}} from the T2L repo (tasks/lol_<id>/metadata.yaml)
 prep/prompts_all.json     the 20 task-pool descriptions + sni_prompts.json (one file for the samplers)
 prep/t2l_sni220.jsonl     T2L training rows: the SFT rows of the 220 training tasks (first 90% of train, <= 1024 tokens),
                           one random training description per row
 prep/t2l_val24.jsonl      24 validation tasks, <= 200 rows each from the last 10% of train, held-out descriptions (checkpoint selection)
 prep/dnd_prompts/<task>_{train,test}.parquet   DnD condition texts "{definition}\\n\\n{instance}" (first 512 train rows / all test rows)
 prep/pools_<list>.json    pool lists; pools/<task>/ holds the SFT LoRA ("final") and the 20 collection snapshots
env: SNI_DIR, T2L_REPO (clone of SakanaAI/text-to-lora), PROMPTS_JSON"""
import json, os, random, re, yaml
import pandas as pd
from transformers import AutoTokenizer
from sni_common import lol_fn, load_split, chat, read_list, MODEL, SNI_DIR as W
TD = os.environ.get("T2L_REPO", "text-to-lora") + "/tasks"
POOL_PROMPTS = os.environ.get("PROMPTS_JSON", "../task_descriptions.json")
os.makedirs(f"{W}/prep/dnd_prompts", exist_ok=True)
L = {n: read_list(n) for n in ["train220", "val24", "unseen36"]}
tok = AutoTokenizer.from_pretrained(MODEL); rng = random.Random(0)
P = {}
for n in L:
    for t in L[n]:
        tid = re.match(r"task(\d+)_", t).group(1); d = yaml.safe_load(open(f"{TD}/lol_{tid}/metadata.yaml"))["descriptions"]
        P[t] = {"train": d[:20], "test": d[20:30]}; assert len(set(d[:30])) == 30, t
json.dump(P, open(f"{W}/prep/sni_prompts.json", "w"), indent=1)
allp = json.load(open(POOL_PROMPTS)); allp.update(P)
json.dump(allp, open(f"{W}/prep/prompts_all.json", "w"), indent=1)
ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
def rows(t, first, cap=None):
    df = load_split(t, "train"); cut = int(len(df) * 0.9); df = df.iloc[:cut] if first else df.iloc[cut:]; out = []
    for _, r in df.iterrows():
        td, pb, ans = lol_fn(r["input"], list(r["output"])); p = chat(tok, td, pb)
        if ntok(p) + ntok(ans + tok.eos_token) > 1024: continue
        out.append((p, ans))
        if cap and len(out) >= cap: break
    return out
with open(f"{W}/prep/t2l_sni220.jsonl", "w") as f:
    for t in L["train220"]:
        for p, ans in rows(t, True): f.write(json.dumps({"task_id": t, "description": rng.choice(P[t]["train"]), "prompt": p, "completion": ans}) + "\n")
with open(f"{W}/prep/t2l_val24.jsonl", "w") as f:
    for t in L["val24"]:
        for i, (p, ans) in enumerate(rows(t, False, cap=200)): f.write(json.dumps({"task_id": t, "description": P[t]["test"][i % 10], "prompt": p, "completion": ans}) + "\n")
for name in L:
    for t in L[name]:
        for sp, cap in [("train", 512), ("test", None)]:
            df = load_split(t, sp); df = df.iloc[:cap] if cap else df; pr = []
            for _, r in df.iterrows():
                td, pb, _ = lol_fn(r["input"], list(r["output"])); pr.append(f"{td}\n\n{pb}")
            pd.DataFrame({"prompt": pr}).to_parquet(f"{W}/prep/dnd_prompts/{t}_{sp}.parquet")
    json.dump([{"domain": "SNI", "dataset": t, "path": f"{W}/pools/{t}", "n": 21} for t in L[name]], open(f"{W}/prep/pools_{name}.json", "w"), indent=1)
print("done")
