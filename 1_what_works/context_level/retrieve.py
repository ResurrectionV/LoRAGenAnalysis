"""RAG retrieval: sentence-boundary chunking, dense retrieval and reranking within each question's own document.

Usage: retrieve.py --split test|val
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from qa_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
a = ap.parse_args()
qtok = AutoTokenizer.from_pretrained(str(SHINE_RUN / "tokenizer"))
ntok = lambda s: len(qtok.encode(s, add_special_tokens=False))


def sentences(text):  # pieces keep their trailing whitespace, so ''.join(pieces) == text
    return [
        m.group(0)
        for m in re.finditer(r'[^\n.!?]*(?:[.!?]+["\')\]]*|\n+|$)\s*', text)
        if m.group(0)
    ]


def chunk(text, lo=150, hi=200, ov=30):
    S = []
    for s in sentences(text):
        n = ntok(s)
        if n <= hi:
            S.append((s, n))
        else:  # a single over-long sentence: hard split by tokens
            ids = qtok.encode(s, add_special_tokens=False)
            for i in range(0, len(ids), hi):
                S.append((qtok.decode(ids[i : i + hi]), min(hi, len(ids) - i)))
    chunks, i, pos = [], 0, 0
    starts = [0]
    for s, _ in S:
        starts.append(starts[-1] + len(s))
    while i < len(S):
        j, tot = i, 0
        while j < len(S) and tot + S[j][1] <= hi:
            tot += S[j][1]
            j += 1
        j = max(j, i + 1)
        chunks.append(
            {"text": "".join(s for s, _ in S[i:j]).strip(), "start": starts[i], "tokens": tot}
        )
        if j >= len(S):
            break
        b, back = j, 0
        while b - 1 > i and back + S[b - 1][1] <= ov * 2 and back < ov:
            back += S[b - 1][1]
            b -= 1
        i = b if b > i else j
    return chunks


docs = load_docs(a.split)
CH = {c: chunk(d["text"]) for c, d in docs.items()}
json.dump(CH, open(DATA / f"chunks_{a.split}.json", "w"))
import numpy as np

nc = np.array([len(v) for v in CH.values()])
tk = np.array([x["tokens"] for v in CH.values() for x in v])
print(
    a.split,
    "docs",
    len(CH),
    "chunks",
    int(nc.sum()),
    "per doc median",
    int(np.median(nc)),
    "max",
    int(nc.max()),
    "| chunk tokens median",
    int(np.median(tk)),
    "max",
    int(tk.max()),
    flush=True,
)
dev = "cuda"
et = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
em = AutoModel.from_pretrained("BAAI/bge-large-en-v1.5", torch_dtype=torch.float16).to(dev).eval()


@torch.no_grad()
def embed(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = et(
            texts[i : i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(dev)
        out.append(torch.nn.functional.normalize(em(**b).last_hidden_state[:, 0].float(), dim=-1))
    return torch.cat(out) if out else torch.zeros(0, 1024, device=dev)


cids = list(CH)
off = {}
flat = []
for c in cids:
    off[c] = len(flat)
    flat += [x["text"] for x in CH[c]]
E = embed(flat)
print("embedded chunks", len(flat), flush=True)
rt = AutoTokenizer.from_pretrained("BAAI/bge-reranker-large")
rm = (
    AutoModelForSequenceClassification.from_pretrained(
        "BAAI/bge-reranker-large", torch_dtype=torch.float16
    )
    .to(dev)
    .eval()
)


@torch.no_grad()
def rerank(pairs, bs=128):
    out = []
    for i in range(0, len(pairs), bs):
        b = rt(
            [p[0] for p in pairs[i : i + bs]],
            [p[1] for p in pairs[i : i + bs]],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(dev)
        out += rm(**b).logits.view(-1).float().tolist()
    return out


for ds in DATASETS:
    Q = load_questions(ds, a.split)
    QE = embed(
        ["Represent this sentence for searching relevant passages: " + q["question"] for q in Q]
    )
    cand, pairs, span = [], [], []
    for qi, q in enumerate(Q):
        n = len(CH[q["cid"]])
        sims = E[off[q["cid"]] : off[q["cid"]] + n] @ QE[qi]
        top = torch.topk(sims, min(20, n)).indices.tolist()
        cand.append((top, sims[top].tolist()))
        span.append((len(pairs), len(pairs) + len(top)))
        pairs += [(q["question"], CH[q["cid"]][i]["text"]) for i in top]
    sc = rerank(pairs)
    with open(DATA / f"retrieval_{a.split}_{ds}.jsonl", "w") as f:
        for q, (top, sim), (s, e) in zip(Q, cand, span):
            order = sorted(range(len(top)), key=lambda i: -sc[s + i])
            f.write(
                json.dumps(
                    {
                        "id": q["id"],
                        "ranked": [top[i] for i in order],
                        "rerank_scores": [sc[s + i] for i in order],
                        "dense_top20": top,
                        "dense_sims": sim,
                    }
                )
                + "\n"
            )
    print(a.split, ds, "questions", len(Q), "reranked pairs", len(pairs), flush=True)
