"""Freeze the test sets.

Usage: prepare.py [--block-contexts 4096]
"""

import argparse, random
from shine_common import *
from qa_common import EVAL_USER_TEMPLATE, load_squad, load_musique
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--block-contexts", type=int, default=4096)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(str(BASE), padding_side="left")
tok.add_tokens(["<RECON>", "<COMP>", "<NOTHING>"])
tok.chat_template = QWEN_TEMPLATE
tok.save_pretrained(RUN / "tokenizer")
squad = load_squad()
pool = list(dict.fromkeys(r["context"] for r in squad))
plen = {s: len(tok.encode(s, add_special_tokens=False)) for s in pool}
groups = {}
for ds in DATASETS:
    if ds == "squad":
        rows = squad
    elif ds == "musique":
        rows = load_musique()
    else:  # SQuAD-N: per-question seed; distractors from the whole dev pool until 2,000 tokens; gold paragraph at a random position
        rows = []
        for q in squad:
            rng = random.Random(int(digest(["squad_n_v1", 42, q["id"]]), 16))
            others = [c for c in pool if c != q["context"]]
            rng.shuffle(others)
            chosen, cur = [], plen[q["context"]]
            for c in others:
                if cur + plen[c] > 2000:
                    break
                chosen.append(c)
                cur += plen[c]
            chosen.insert(rng.randint(0, len(chosen)), q["context"])
            rows.append(
                {**q, "context": "\n\n".join(f"Passage {i+1}: {c}" for i, c in enumerate(chosen))}
            )
    for q in rows:
        ids = tok(q["context"], truncation=True, max_length=4096)["input_ids"]
        cid = digest(ids)
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": EVAL_USER_TEMPLATE.format(question=q["question"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        row = {
            "dataset": ds,
            "id": str(q["id"]),
            "question": q["question"],
            "gold": q["golds"],
            "prompt_ids": tok(prompt, truncation=True, max_length=4096)["input_ids"],
            "context_hash": cid,
        }
        groups.setdefault(cid, {"cid": cid, "input_ids": ids, "questions": []})["questions"].append(
            row
        )
    print(ds, len(rows), "questions; unique contexts so far", len(groups), flush=True)
ordered = sorted(groups.values(), key=lambda g: (len(g["input_ids"]), g["cid"]))
for n, off in enumerate(range(0, len(ordered), a.block_contexts)):
    write(RUN / "blocks" / f"{n:05d}.json", {"groups": ordered[off : off + a.block_contexts]})
