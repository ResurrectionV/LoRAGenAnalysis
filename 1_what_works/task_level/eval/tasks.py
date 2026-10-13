"""Test items, prompts, decoding budgets and scorers of the nine task families of the task-level tables."""

import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", "data")
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-1.7B-Base")
L = "ABCDE"
MC = {"art", "piqa", "ecqa", "esnli"}
SYS_CODE = "You are a professional Python software engineer. Return only Python code."
SYS_CG = "Write one coherent sentence that uses all of the given concepts."


def chat(tok, system, user, shots=()):
    msgs = (
        [{"role": "system", "content": system}] + list(shots) + [{"role": "user", "content": user}]
    )
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- prompts (identical to the SFT training rows)
def build(name, df):
    out = []
    for _, r in df.iterrows():
        if name == "art":
            s = "You are given two observations. Choose the hypothesis that better explains what happened in between."
            opts = [r.hypothesis_1, r.hypothesis_2]
            gi = int(r.label) - 1
            p = (
                f"Observation 1: {r.observation_1}\nObservation 2: {r.observation_2}\n\n"
                + "\n".join(f"({L[i]}) {o}" for i, o in enumerate(opts))
            )
            out.append((s, p, L[gi], None))
        elif name == "piqa":
            s = "Choose the solution that is physically sensible for the given goal."
            opts = [r.sol1, r.sol2]
            gi = int(r.label)
            out.append(
                (
                    s,
                    f"Goal: {r.goal}\n\n" + "\n".join(f"({L[i]}) {o}" for i, o in enumerate(opts)),
                    L[gi],
                    None,
                )
            )
        elif name == "ecqa":
            s = "Answer the commonsense question. Explain briefly, then give the answer."
            opts = [r.q_op1, r.q_op2, r.q_op3, r.q_op4, r.q_op5]
            if r.q_ans not in opts:
                continue
            out.append(
                (
                    s,
                    f"{r.q_text}\n\n" + "\n".join(f"({L[i]}) {o}" for i, o in enumerate(opts)),
                    L[opts.index(r.q_ans)],
                    None,
                )
            )
        elif name == "esnli":
            s = "Decide whether the premise entails the hypothesis, contradicts it, or neither. Explain briefly, then give the answer."
            out.append(
                (
                    s,
                    f"Premise: {r.premise}\nHypothesis: {r.hypothesis}",
                    ["entailment", "neutral", "contradiction"][int(r.label)],
                    None,
                )
            )
        else:  # kodcode_*
            out.append((SYS_CODE, str(r.question).strip(), None, {"pytest": str(r.test)}))
    return out


# ---------------------------------------------------------------- answer extraction
def extract_mc(t, n):
    """Strict: 'answer is (X)', a final '(X)', or a bare letter line."""
    for pat in [
        r"answer is\s*\(?\s*([A-E])\s*\)?",
        r"\(\s*([A-E])\s*\)\s*$",
        r"^\s*\(?([A-E])\)?\s*$",
    ]:
        m = list(re.finditer(pat, t, re.IGNORECASE | re.MULTILINE))
        if m:
            c = m[-1].group(1).upper()
            if L.index(c) < n:
                return c
    return None


def extract_nli(t):
    m = list(re.finditer(r"answer is\s+(entailment|neutral|contradiction)", t, re.IGNORECASE))
    return m[-1].group(1).lower() if m else None


def extract_mc_lenient(t, n):
    """Lenient (reported): 'answer is (X)' wins; an output that restates the options (>= 2 line-initial markers) is no answer;
    otherwise the first '(X)' in the text; otherwise a bare letter line."""
    m = list(re.finditer(r"answer is\s*\(?\s*([A-E])\s*\)?", t, re.IGNORECASE))
    if m and L.index(m[-1].group(1).upper()) < n:
        return m[-1].group(1).upper()
    if len(set(re.findall(r"^\s*\(([A-E])\)", t, re.MULTILINE))) >= 2:
        return None
    m = re.search(r"\(\s*([A-E])\s*\)", t)
    if m and L.index(m.group(1).upper()) < n:
        return m.group(1).upper()
    m = re.search(r"^\s*\(?([A-E])\)?\s*$", t, re.MULTILINE)
    if m and L.index(m.group(1).upper()) < n:
        return m.group(1).upper()
    return None


def extract_nli_lenient(t):
    """Lenient (reported): 'answer is <label>' wins; otherwise keyword rules on the verdict."""
    m = list(re.finditer(r"answer is\s+(entailment|neutral|contradiction)", t, re.IGNORECASE))
    if m:
        return m[-1].group(1).lower()
    x = t.lower()
    if re.search(
        r"\bneither\b|\bnor\b[^.]*contradict|\bneutral\b|not enough information|cannot be (determined|inferred|concluded)|not possible to (tell|determine|say)",
        x,
    ):
        return "neutral"
    if re.search(r"\bcontradict(s|ion|ed|ory)?\b", x) and not re.search(
        r"(not|n't|nor)\s+(directly\s+)?contradict", x
    ):
        return "contradiction"
    if re.search(
        r"does not (necessarily )?(entail|imply|follow)|doesn't (necessarily )?(entail|imply)|not (necessarily )?entailed",
        x,
    ):
        return "neutral"
    if re.search(r"\bentail(s|ed|ment)?\b|\bimplies\b|follows from", x):
        return "entailment"
    return None


def extract_mathqa(t):
    m = re.findall(r"answer is\s*\(?\s*([A-Ea-e])\s*\)?", t)
    return m[-1].upper() if m else None


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def last_number(text):  # GSM8K
    m = _NUM.findall(text.replace("$", ""))
    if not m:
        return None
    try:
        return float(m[-1].rstrip(".").replace(",", ""))
    except ValueError:
        return None


def _boxed_last(t):
    """content of the last \\boxed{...}, with brace matching"""
    i = t.rfind("\\boxed")
    if i < 0:
        return None
    j = t.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(t):
        if t[k] == "{":
            depth += 1
        elif t[k] == "}":
            depth -= 1
            if depth == 0:
                return t[j + 1 : k]
        k += 1
    return t[j + 1 :]


def norm_math(s):
    """normalise a final MATH answer: strip $ / spaces / trailing period, \\text{..} -> .., dfrac -> frac, drop \\left \\right
    ^\\circ and thousands commas; numeric strings compare as floats"""
    s = str(s).strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = (
        s.replace("\\dfrac", "\\frac")
        .replace("\\tfrac", "\\frac")
        .replace("\\left", "")
        .replace("\\right", "")
    )
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    s = s.rstrip(".").strip()
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
    try:
        return "%.6g" % float(s)
    except ValueError:
        return re.sub(r"\s+", "", s).lower()


def parse_math(text):
    """final answer of an output: 'The answer is: X' > '#### X' > last \\boxed{} > last number"""
    t = text or ""
    m = list(re.finditer(r"[Tt]he answer is:?\s*(.+)", t))
    if m:
        return m[-1].group(1).strip().split("\n")[0]
    m = list(re.finditer(r"####\s*(.+)", t))
    if m:
        return m[-1].group(1).strip().split("\n")[0]
    b = _boxed_last(t)
    if b is not None:
        return b.strip()
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    return m[-1] if m else ""


# ---------------------------------------------------------------- code execution
def strip_code(t):
    m = re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
    return (m[0] if m else t).strip()


def run_pytest(sol, test, timeout=25):
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "solution.py"), "w").write(sol)
        open(os.path.join(d, "test_sol.py"), "w").write(test)
        try:
            return (
                subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "-x", "test_sol.py"],
                    cwd=d,
                    capture_output=True,
                    timeout=timeout,
                ).returncode
                == 0
            )
        except Exception:
            return False


# ---------------------------------------------------------------- CommonGen
def first_sentence(t):
    t = t.strip()
    m = re.search(r"[.!?]", t)
    return (t[: m.end()] if m else t.split("\n")[0]).strip()


def _commongen(tok):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.rouge.rouge import Rouge

    d = pd.read_parquet(f"{DATA_DIR}/dataset/commongen/validation.parquet")
    sets = (
        d.groupby("concept_set_idx")
        .agg(concepts=("concepts", "first"), refs=("target", list))
        .reset_index()
    )  # 992 concept sets
    gts = PTBTokenizer().tokenize(
        {i: [{"caption": r} for r in refs] for i, refs in enumerate(sets.refs)}
    )

    def score(texts):  # ROUGE-L of the first sentence against all references
        h = PTBTokenizer().tokenize(
            {i: [{"caption": first_sentence(t)}] for i, t in enumerate(texts)}
        )
        sc, scs = Rouge().compute_score(gts, h)
        cov = [
            sum(c.lower()[:4] in t.lower() for c in cs) / len(cs)
            for cs, t in zip(sets.concepts, texts)
        ]
        return {
            "main": float(sc) * 100,
            "coverage": float(np.mean(cov)) * 100,
            "per_item": [float(x) for x in scs],
        }

    return (
        [(SYS_CG, "Concepts: " + ", ".join(list(c)), None, None) for c in sets.concepts],
        128,
        4096,
        score,
    )


# ---------------------------------------------------------------- tasks
class Task:
    pass


def load_task(name, tok, n_code=500):
    """n_code: KodCode test items (sample with seed 42); None = whole test split."""
    ntok = lambda p: len(tok(p)["input_ids"])
    if name == "gsm8k_rft":
        df = pd.read_parquet(f"{DATA_DIR}/sft/gsm8k_rft/test.parquet")  # 1,317 problems
        items = [(r.system, r.prompt, str(r.answer), None) for r in df.itertuples()]
        mt, ctx = 512, 1024

        def ok(t, it):
            p, g = last_number(t), last_number(it[2])
            return p is not None and g is not None and abs(p - g) < 1e-4

    elif name == "math_rft":
        df = pd.read_parquet(f"{DATA_DIR}/sft/math_rft/test_full.parquet")  # 4,327 problems
        items = [(r.system, r.prompt, norm_math(r.answer), None) for r in df.itertuples()]
        mt, ctx = 1536, 2560
        ok = lambda t, it: norm_math(parse_math(t)) == it[2]
    elif name == "mathqa":
        df = pd.read_parquet(f"{DATA_DIR}/sft/mathqa/test.parquet").head(1000)
        items = [(r.system, r.prompt, r.answer, None) for r in df.itertuples()]
        mt, ctx = 768, 3072
        ok = lambda t, it: extract_mathqa(t) == it[2]
    elif name in MC:
        items = build(name, pd.read_parquet(f"{DATA_DIR}/dataset/{name}/test.parquet"))
        mt, ctx = 512, 2048  # full test split
        items = [it for it in items if ntok(chat(tok, it[0], it[1])) + mt < ctx]
        nopt = 5 if name == "ecqa" else 2
        ok = (
            (lambda t, it: extract_nli_lenient(t) == it[2])
            if name == "esnli"
            else (lambda t, it: extract_mc_lenient(t, nopt) == it[2])
        )
        strict = (
            (lambda t, it: extract_nli(t) == it[2])
            if name == "esnli"
            else (lambda t, it: extract_mc(t, nopt) == it[2])
        )
    elif name == "commongen":
        items, mt, ctx, score = _commongen(tok)
    elif name.startswith("kodcode_"):
        df = pd.read_parquet(f"{DATA_DIR}/dataset/{name}/test.parquet")
        if n_code and len(df) > n_code:
            df = df.sample(n_code, random_state=42)
        items = build(name, df)
        mt, ctx = 640, 4096
        items = [it for it in items if ntok(chat(tok, it[0], it[1])) + mt < ctx]
        ok = lambda t, it: run_pytest(strip_code(t), it[3]["pytest"])
    else:
        raise ValueError(name)
    if name != "commongen":

        def score(texts):
            if name.startswith("kodcode_"):
                with ThreadPoolExecutor(
                    max_workers=int(os.environ.get("SCORE_WORKERS", "4"))
                ) as ex:
                    per = list(ex.map(lambda z: ok(*z), zip(texts, items)))
            else:
                per = [ok(t, it) for t, it in zip(texts, items)]
            r = {"main": float(np.mean(per)) * 100, "per_item": [float(x) for x in per]}
            if name in MC:
                r["strict"] = float(np.mean([strict(t, it) for t, it in zip(texts, items)])) * 100
            return r

    T = Task()
    T.name, T.items, T.max_tokens, T.ctx, T.score = name, items, mt, ctx, score
    T.prompts = [chat(tok, s, p) for s, p, _, _ in items]
    T.train_file = f"{DATA_DIR}/sft/{name}/train.parquet"
    return T
