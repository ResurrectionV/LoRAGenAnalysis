"""High-budget Context Distillation data: up to 300 training questions per context, for one or more blocks of contexts.

Usage: cd300_prep.py --model qwen|mistral --split test|val --blocks FILE... --out DIR
"""

import argparse, math, pickle, string, time
from collections import defaultdict
import numpy as np
from qa_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["qwen", "mistral"])
ap.add_argument("--split", default="test")
ap.add_argument("--blocks", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--target", type=int, default=300)
ap.add_argument("--gpu-frac", type=float, default=0.95)
a = ap.parse_args()
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

path = QWEN if a.model == "qwen" else MISTRAL
tok = AutoTokenizer.from_pretrained(path)
stop = [151645, 151643] if a.model == "qwen" else None
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
docs = load_docs(a.split)
CH = json.load(open(DATA / f"chunks_{a.split}.json"))
Q28 = pickle.load(
    open(DATA / f"cd_{a.model}_{a.split}{'_sub' if a.split == 'val' else ''}_teacher.pkl", "rb")
)
norm = lambda s: " ".join(
    re.sub(
        r"\b(a|an|the)\b", " ", "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    ).split()
)


def qf1(x, y):
    x, y = norm(x).split(), norm(y).split()
    c = sum(min(x.count(w), y.count(w)) for w in set(x))
    return 0.0 if c == 0 else 2 * c / (len(x) + len(y))


QP = (
    "Passage:\n{chunk}\n\nWrite {n} different questions about facts stated in this passage. Each question must be answerable with a short span "
    "(a few words) taken from the passage, and must be understandable on its own: name the people, places and things explicitly and never say "
    '"the passage" or "the text". Output exactly {n} lines, one question per line, with no numbering and no answers.'
)
TQ = defaultdict(list)
for ds in DATASETS:
    for q in load_questions(ds, a.split):
        TQ[q["cid"]].append(q["question"])
llm = LLM(
    model=path,
    dtype="bfloat16",
    gpu_memory_utilization=a.gpu_frac,
    max_model_len=8192,
    max_num_seqs=256,
    enable_prefix_caching=True,
    enforce_eager=True,
    seed=42,
    generation_config="vllm",
    max_logprobs=64,
)


def teach(pairs):
    P = [
        {
            "prompt_token_ids": tok.encode(
                build_prompt(
                    {
                        "context_block": context_block(docs[c]["datasets"][0], docs[c]["text"]),
                        "question": q,
                    },
                    tok,
                ),
                add_special_tokens=False,
            )
        }
        for c, q in pairs
    ]
    O = llm.generate(
        P,
        SamplingParams(temperature=0, max_tokens=32, seed=42, logprobs=64, stop_token_ids=stop),
        use_tqdm=False,
    )
    res = []
    for (c, q), o in zip(pairs, O):
        g = o.outputs[0]
        ids = list(g.token_ids)
        ti = np.zeros((len(ids), 64), dtype=np.int32)
        tl = np.full((len(ids), 64), -1e4, dtype=np.float32)
        for t, d in enumerate(g.logprobs):
            kv = sorted(d.items(), key=lambda kv: -kv[1].logprob)[:64]
            ti[t, : len(kv)] = [k for k, _ in kv]
            tl[t, : len(kv)] = [v.logprob for _, v in kv]
        res.append(
            {
                "question": q,
                "answer": g.text,
                "ans_ids": ids,
                "top_ids": ti,
                "top_lp": tl.astype(np.float16),
            }
        )
    return res


for bf in a.blocks:
    name = Path(bf).stem
    pk = out / f"teacher_{name}.pkl"
    if pk.exists():
        continue
    cids = [c for c in json.load(open(bf)) if c in docs]
    t0 = time.time()
    items = []
    for c in cids:
        k = len(CH[c])
        calls = math.ceil(math.ceil(420 / k) / 15)
        for i in range(k):
            for r in range(calls):
                items.append((c, i))
    outs = llm.generate(
        [chat(tok, QP.format(chunk=CH[c][i]["text"], n=15)) for c, i in items],
        [
            SamplingParams(
                temperature=1.0, top_p=0.95, max_tokens=720, seed=1000 + j, stop_token_ids=stop
            )
            for j in range(len(items))
        ],
        use_tqdm=False,
    )
    t_gen = time.time() - t0
    new = defaultdict(list)
    seen = {c: {norm(t["question"]) for t in Q28.get(c, [])} for c in cids}
    st = dict(generated=0, dropped_vs_test=0, dropped_dup=0)
    for (c, i), o in zip(items, outs):
        for line in o.outputs[0].text.split("\n"):
            line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip()
            if not (line.endswith("?") and 4 <= len(line.split()) <= 60):
                continue
            st["generated"] += 1
            nq = norm(line)
            if any(norm(t) == nq or qf1(t, line) >= 0.8 for t in TQ[c]):
                st["dropped_vs_test"] += 1
                continue
            if nq in seen[c]:
                st["dropped_dup"] += 1
                continue
            seen[c].add(nq)
            new[c].append(line)
    for c in cids:
        random.Random(int(c[:8], 16)).shuffle(new[c])
    pairs = [(c, q) for c in cids for q in new[c][: max(0, a.target - len(Q28.get(c, [])))]]
    t1 = time.time()
    TN = defaultdict(list)
    for (c, q), t in zip(pairs, teach(pairs)):
        TN[c].append(t)
    lv = {c: list(Q28.get(c, [])) + TN[c] for c in cids}
    n = [len(v) for v in lv.values()]
    tmp = pk.with_suffix(".tmp")
    pickle.dump(lv, open(tmp, "wb"))
    tmp.replace(pk)
    st.update(
        contexts=len(cids),
        questions_median=int(np.median(n)),
        questions_min=int(min(n)),
        questions_mean=float(np.mean(n)),
        gen_seconds=t_gen,
        teacher_seconds=time.time() - t1,
        gen_s_per_context=t_gen / len(cids),
        teacher_s_per_context=(time.time() - t1) / len(cids),
    )
    json.dump(st, open(out / f"stats_{name}.json", "w"), indent=1)
    print(name, json.dumps(st), flush=True)
