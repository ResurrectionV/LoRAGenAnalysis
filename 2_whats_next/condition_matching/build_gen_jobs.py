"""Generation job lists for the SNI-trained generators. One json per generator: [{"id", "set", "out", "cfg", <condition>}].
Matched conditions (the task's own condition):
  t2l      one adapter per held-out description of the task
  loragen  mean FLAN-T5 embedding of the task's ten held-out descriptions; samples differ by the noise seed crc32("<task>/<i>")
  dnd      128 unlabeled prompts drawn with replacement from the task's test set, rng seed 1000 * i + crc32(task) % 997
Sets: unseen36 x 10 conditions, seen220 x 3 conditions.
Uninformative conditions (natural text that describes no task): 100 random English-Wikipedia sentences, word-length matched
to the held-out descriptions -> T2L: sentences 0, 10, ..., 90; LoRAGen: 10 conditions = mean of sentences [10i, 10i + 10);
DnD: 10 batches of 128 Wikipedia passages, word-length matched to the test prompts. Texts are saved in prep/uninformative.json.
Mismatched conditions need no extra adapters: the adapter of task A is evaluated on task B (build_eval_jobs.py).
env: SNI_DIR, WIKI_PARQUET (shard train-00016-of-00041 of wikimedia/wikipedia 20231101.en)"""
import json, os, random, re, sys, zlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level/sni"))
from sni_common import SNI_DIR as W, read_list as rd
WIKI_PARQUET = os.environ.get("WIKI_PARQUET", "train-00016-of-00041.parquet")
P = json.load(open(f"{W}/prep/prompts_all.json")); crc = lambda s: zlib.crc32(s.encode())
cfg = lambda t: f"{W}/bank/lora/{t}/adapter_config.json"
SETS = [("unseen36", 10), ("seen220", 3)]; TASKS = {"unseen36": rd("unseen36"), "seen220": rd("train220")}
PR = {}
def prompts(t):
    if t not in PR: PR[t] = pd.read_parquet(f"{W}/prep/dnd_prompts/{t}_test.parquet")["prompt"].dropna().astype(str).tolist()
    return PR[t]
# ---------------- uninformative texts ----------------
UF = f"{W}/prep/uninformative.json"
if not os.path.exists(UF):
    wk = pd.read_parquet(WIKI_PARQUET, columns=["title", "text"])
    wk = wk[wk.text.str.len() > 6000].sample(6000, random_state=0).reset_index(drop=True); rng = random.Random(0)
    sents = []
    for tx in wk.text[:1500]:
        for p in [p for p in tx.split("\n") if len(p.split()) > 40][:3]:
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p):
                n = len(s.split())
                if 6 <= n <= 80 and s[0].isupper() and s[-1] == "." and "|" not in s: sents.append(s)
    rng.shuffle(sents); nw = np.array([len(s.split()) for s in sents]); tl = TASKS["unseen36"]
    dl = [len(d.split()) for t in tl for d in P[t]["test"]]; used = set(); S = []
    for i in range(100):    # sentences with the word count of a random held-out description
        L = rng.choice(dl); c = [j for j in np.flatnonzero(np.abs(nw - L) <= 1) if j not in used] or [j for j in np.argsort(np.abs(nw - L)) if j not in used][:1]
        j = int(rng.choice(list(c))); used.add(j); S.append(sents[j])
    pl = [len(p.split()) for t in tl for p in prompts(t)]; B = []
    for b in range(10):     # passages with the word count of a random test prompt
        row = []
        while len(row) < 128:
            L = max(5, rng.choice(pl)); w = wk.text[rng.randrange(len(wk))].replace("\n", " ").split()
            if len(w) < L + 50: continue
            s0 = rng.randrange(0, len(w) - L); row.append(" ".join(w[s0:s0 + L]))
        B.append(row)
    json.dump({"sentences": S, "passage_batches": B}, open(UF, "w"), indent=1)
U = json.load(open(UF)); anycfg = cfg(TASKS["seen220"][0])
J = {"t2l": [], "loragen": [], "dnd": []}
for sname, n in SETS:
    for t in TASKS[sname]:
        held = P[t]["test"]; assert len(held) == 10; pr = prompts(t)
        for i in range(n):
            J["t2l"].append({"id": f"{t}/sample{i+1}", "set": sname, "out": f"{W}/gen/t2l/{t}/sample{i+1}", "cfg": cfg(t), "text": held[i]})
            J["loragen"].append({"id": f"{t}/g{i}", "set": sname, "out": f"{W}/gen/loragen/{t}/g{i}", "cfg": cfg(t), "texts": held, "seed": crc(f"{t}/{i}")})
            rng = random.Random(1000 * i + crc(t) % 997)
            J["dnd"].append({"id": f"{t}/g{i}", "set": sname, "out": f"{W}/gen/dnd/{t}/g{i}", "cfg": cfg(t), "prompts": [pr[rng.randrange(len(pr))] for _ in range(128)]})
for i in range(10):
    J["t2l"].append({"id": f"_uninf_sni/u{i}", "set": "uninf", "out": f"{W}/gen/t2l/_uninf_sni/u{i}", "cfg": anycfg, "text": U["sentences"][10 * i]})
    J["loragen"].append({"id": f"_uninf_sni/u{i}", "set": "uninf", "out": f"{W}/gen/loragen/_uninf_sni/u{i}", "cfg": anycfg, "texts": U["sentences"][10 * i:10 * i + 10], "seed": crc(f"uninf_sni/{i}")})
    J["dnd"].append({"id": f"_uninf_sni/u{i}", "set": "uninf", "out": f"{W}/gen/dnd/_uninf_sni/u{i}", "cfg": anycfg, "prompts": U["passage_batches"][i]})
for m in J: json.dump(J[m], open(f"{W}/prep/genjobs_{m}.json", "w")); print(m, len(J[m]), "jobs")
