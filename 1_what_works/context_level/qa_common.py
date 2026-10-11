"""Shared pieces of the context-level experiments: prompts, answer extraction, dataset loaders, frozen test files, F1 / EM.

Environment
  QWEN_MODEL     Qwen3-8B (default "Qwen/Qwen3-8B"; SHINE uses its own local copy, see shine/)
  MISTRAL_MODEL  default "mistralai/Mistral-7B-Instruct-v0.2"
  GA_REPO        clone of https://github.com/chentong0/generative-adapter (SQuAD-style F1 / EM in fastlora/squad_utils.py)
  SHINE_RUN      run directory of shine/ (frozen test sets, tokenizer, exported base model)
  CTX_DIR        work directory: data/ (frozen documents, questions, retrieval, teacher targets), results/"""
import json, os, random, re, sys
from pathlib import Path

CTX_DIR = Path(os.environ.get("CTX_DIR", "runs/context")); DATA = CTX_DIR / "data"; RESULTS = CTX_DIR / "results"
QWEN = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-8B"); MISTRAL = os.environ.get("MISTRAL_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
GA_REPO = os.environ.get("GA_REPO", "generative-adapter")
SHINE_RUN = Path(os.environ.get("SHINE_RUN", "runs/shine"))      # frozen sets and tokenizer written by shine/prepare.py
DATASETS = ["squad", "musique", "squad_n"]

# context in the prompt (In-Context, RAG, teacher of context distillation)
PROMPT_TEMPLATE = (
    "Answer the question by extracting the shortest possible span from the passage(s) "
    "(typically a few words). Do NOT write full sentences. Output only the span itself.\n\n"
    "{context_block}\n\n"
    "Question: {question}\n\n"
    "Short answer:"
)
# question only (the context is in the adapter: SHINE, Generative Adapter, context distillation)
EVAL_USER_TEMPLATE = (
    "Answer the question with the shortest possible span (typically a few words). "
    "Do NOT write full sentences. Output only the answer.\n\n"
    "Question: {question}\n\n"
    "Short answer:"
)


def chat(tok, user):
    """one user turn, generation prompt, thinking disabled where the template supports it"""
    try: return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)

def build_prompt(ex, tok):
    return chat(tok, PROMPT_TEMPLATE.format(context_block=ex["context_block"].strip(), question=ex["question"].strip()))

def context_block(ds, text):
    return ("Passage: " if ds == "squad" else "") + text

def extract_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    line = text.split("\n", 1)[0]
    line = re.sub(r"^\s*(short\s+)?answer\s*:\s*", "", line, flags=re.IGNORECASE)
    line = re.sub(r"\*+", "", line)
    return line.strip().rstrip(".").strip()

def metrics():
    sys.path.insert(0, GA_REPO)
    from fastlora.squad_utils import f1_score, exact_match_score, metric_max_over_ground_truths as mx
    return lambda p, g: mx(f1_score, p, g), lambda p, g: mx(exact_match_score, p, g)

def summarize(rows):
    n = max(len(rows), 1); return dict(n=len(rows), f1=100 * sum(r["f1"] for r in rows) / n, em=100 * sum(r["em"] for r in rows) / n)


# ---------------------------------------------------------------- source datasets (full dev sets)
def load_squad(seed=42):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    pq = hf_hub_download(repo_id="rajpurkar/squad", filename="plain_text/validation-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(pq).reset_index(drop=True); df = df.sample(n=len(df), random_state=seed).reset_index(drop=True)
    return [{"id": r["id"], "context": r["context"], "question": r["question"], "golds": list(r["answers"]["text"]) or [""]} for _, r in df.iterrows()]

def load_musique(seed=42):
    from huggingface_hub import hf_hub_download
    fn = hf_hub_download(repo_id="dgslibisey/MuSiQue", filename="musique_ans_v1.0_dev.jsonl", repo_type="dataset")
    rows = [r for r in map(json.loads, open(fn)) if r.get("answerable", True)]; random.Random(seed).shuffle(rows)
    out = []
    for row in rows:
        ctx = "\n\n".join(f"Title: {p['title']}\nText: {p['paragraph_text']}" for p in row["paragraphs"])
        out.append({"id": row["id"], "context": ctx, "question": row["question"], "golds": [row["answer"]] + list(row.get("answer_aliases", []) or [])})
    return out


# ---------------------------------------------------------------- frozen files written by prepare.py
def load_docs(split="test"):
    return {d["cid"]: d for d in map(json.loads, open(DATA / f"docs_{split}.jsonl"))}

def load_questions(ds, split="test"):
    return [json.loads(l) for l in open(DATA / f"questions_{split}_{ds}.jsonl")]
