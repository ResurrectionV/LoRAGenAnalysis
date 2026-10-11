"""Shared helpers for the Super-NaturalInstructions (SNI) experiments: data access, prompt layout, metric.

Data: the per-task datasets `Lots-of-LoRAs/<task>` on the Hugging Face hub (train / test splits), read from the local hub cache.
Prompt: chat template with system = task definition, user = instance; target = answer + EOS (the layout of the 20 task pools).
Run directory SNI_DIR: lists/{train220,val24,unseen36}.txt, bank/lora/<task>, bank/collect/<task>/stepNNN, prep/, gen/, eval/."""
import glob, os, re, string
import numpy as np, pandas as pd

HF_HUB = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
SNI_DIR = os.environ.get("SNI_DIR", "runs/sni")
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-1.7B-Base")
read_list = lambda name: [l.strip() for l in open(f"{SNI_DIR}/lists/{name}.txt") if l.strip()]


def lol_fn(inp, out):
    """(task definition, instance, answer) from a Lots-of-LoRAs row; same parsing as the T2L code base."""
    task_def = inp.split("Definition: ")[1].split("\n\nPositive Example")[0]
    task_def += " Please complete the task without any explanation."
    if len(out) > 1:
        task_def += "\nThe answer should be a comma-separated list of possible completions."
    problem = inp.split("Now complete the following example -")[1].split("Input: ")[1].split("\nOutput:")[0]
    return task_def, problem, ", ".join(out)


def load_split(task, sp):
    f = glob.glob(f"{HF_HUB}/datasets--Lots-of-LoRAs--{task}/snapshots/*/data/{sp}-*.parquet")
    return pd.read_parquet(f[0]) if f else None


def chat(tok, task_def, user):
    return tok.apply_chat_template([{"role": "system", "content": task_def}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


def few_shot(raw, k=2):
    """the first k positive examples of the task definition"""
    out = []
    for i in range(1, k + 1):
        m = re.search(rf"Positive Example {i} -\nInput: (.*?)\nOutput: (.*?)(?:\nExplanation:|\n\n)", raw, re.S)
        if m: out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def test_items(tok, task, n=100, max_len=1536):
    """First n test rows of a task -> (prompts, 2-shot prompts, references).
    A row is kept if its prompt, rendered as one user message "{definition}\\n\\n{instance}" (with and without the two
    definition examples), leaves room for 512 new tokens within max_len."""
    one_msg = lambda m: tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ntok = lambda p: len(tok(p, add_special_tokens=False)["input_ids"])
    df = load_split(task, "test"); P, F, R = [], [], []
    for _, r in df.iloc[:n].iterrows():
        td, pb, ans = lol_fn(r["input"], list(r["output"]))
        demo = "".join(f"Input: {x}\nOutput: {y}\n\n" for x, y in few_shot(r["input"]))
        if max(ntok(one_msg(f"{td}\n\n{pb}")), ntok(one_msg(f"{td}\n\n{demo}Input: {pb}\nOutput:"))) + 512 > max_len: continue
        P.append(chat(tok, td, pb)); F.append(chat(tok, td, f"{demo}Input: {pb}\nOutput:")); R.append(ans)
    return P, F, R


# ---------------------------------------------------------------- metric
_pun = str.maketrans("", "", string.punctuation)
def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower().translate(_pun))

def pick_metric(refs):
    """exact match for closed-set and short-answer tasks, ROUGE-L otherwise"""
    u = len(set(refs)); w = np.median([len(r.split()) for r in refs])
    if u <= 20 and w <= 4: return "em"
    if w <= 4: return "em+r"
    return "rouge"

def score(kind, preds, refs):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    ems = np.array([float(norm(p) == norm(r)) for p, r in zip(preds, refs)]) * 100
    rls = np.array([sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)]) * 100
    per = ems if kind.startswith("em") else rls
    return dict(em=round(float(ems.mean()), 2), rouge=round(float(rls.mean()), 2), metric=kind,
                main=round(float(per.mean()), 2), per_item=[round(float(x), 4) for x in per])
