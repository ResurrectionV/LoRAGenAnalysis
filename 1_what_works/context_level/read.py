"""Prompt-side baselines: the context (whole document = In-Context, retrieved chunks = RAG) goes into the prompt.

Usage: read.py --model qwen|mistral --mode icl|rag [--k 1 2 3 5 10 20] [--split test|val] --datasets squad musique squad_n
"""

import argparse, time
from qa_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["qwen", "mistral"])
ap.add_argument("--mode", required=True, choices=["icl", "rag"])
ap.add_argument("--k", type=int, nargs="*", default=[0])
ap.add_argument("--split", default="test")
ap.add_argument("--datasets", nargs="+", default=DATASETS)
ap.add_argument("--max-tokens", type=int, default=32)
ap.add_argument("--gpu-frac", type=float, default=0.95)
a = ap.parse_args()
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

path = QWEN if a.model == "qwen" else MISTRAL
tok = AutoTokenizer.from_pretrained(path)
f1f, emf = metrics()
RESULTS.mkdir(parents=True, exist_ok=True)
docs = load_docs(a.split)
llm = LLM(
    model=path,
    dtype="bfloat16",
    gpu_memory_utilization=a.gpu_frac,
    max_model_len=8192,
    max_num_seqs=128,
    enable_prefix_caching=True,
    enforce_eager=True,
    seed=42,
    generation_config="vllm",
)
sp = SamplingParams(
    temperature=0,
    top_p=1,
    max_tokens=a.max_tokens,
    seed=42,
    stop_token_ids=[151645, 151643] if a.model == "qwen" else None,
)
for ds in a.datasets:
    Q = load_questions(ds, a.split)
    for k in a.k if a.mode == "rag" else [0]:
        out = (
            RESULTS / f"{a.model}_{a.mode}{f'_k{k}' if a.mode == 'rag' else ''}_{a.split}_{ds}.json"
        )
        if out.exists():
            continue
        if a.mode == "rag":
            R = {
                r["id"]: r for r in map(json.loads, open(DATA / f"retrieval_{a.split}_{ds}.jsonl"))
            }
            CH = json.load(open(DATA / f"chunks_{a.split}.json"))
            ctx = []
            for q in Q:  # top-k after reranking, then put back in document order
                sel = sorted(R[q["id"]]["ranked"][:k])
                ctx.append("\n\n".join(CH[q["cid"]][i]["text"] for i in sel))
        else:
            ctx = [docs[q["cid"]]["text"] for q in Q]
        ids = [
            tok.encode(
                build_prompt(
                    {"context_block": context_block(ds, c), "question": q["question"]}, tok
                ),
                add_special_tokens=False,
            )
            for q, c in zip(Q, ctx)
        ]
        over = sum(len(x) + a.max_tokens > 8192 for x in ids)
        assert over == 0, (ds, over)
        t0 = time.time()
        outs = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)
        rows = []
        for q, x, o in zip(Q, ids, outs):
            raw = o.outputs[0].text
            pred = extract_answer(raw)
            rows.append(
                {
                    **q,
                    "raw": raw,
                    "pred": pred,
                    "prompt_tokens": len(x),
                    "finish": o.outputs[0].finish_reason,
                    "f1": f1f(pred, q["golds"]),
                    "em": emf(pred, q["golds"]),
                }
            )
        s = {
            **summarize(rows),
            "model": path,
            "mode": a.mode,
            "k": k,
            "dataset": ds,
            "split": a.split,
            "max_tokens": a.max_tokens,
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / len(rows),
            "length_stops": sum(r["finish"] == "length" for r in rows),
            "seconds": time.time() - t0,
        }
        json.dump({"summary": s, "rows": rows}, open(out, "w"))
        print(
            json.dumps({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in s.items()}),
            flush=True,
        )
