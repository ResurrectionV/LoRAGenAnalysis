"""Context-level cost as a function of context length (Qwen3-8B, batch size 1, one GPU, bf16)."""

import argparse, os, sys, time, numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../context_level"))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../context_level/shine")
)
from qa_common import *

OUT = CTX_DIR / "efficiency"
OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--per-bin", type=int, default=12)
ap.add_argument("--model", default="qwen")
a = ap.parse_args()
from transformers import AutoTokenizer

BINS = [100, 200, 400, 800, 1200, 2000, 3000, 4000]
tok0 = AutoTokenizer.from_pretrained(QWEN)
docs = load_docs("test")
Q = {}
for ds in DATASETS:
    for q in load_questions(ds, "test"):
        Q.setdefault(q["cid"], q["question"])
L = {
    c: len(tok0(d["text"], add_special_tokens=False)["input_ids"])
    for c, d in docs.items()
    if c in Q
}
sel = {}
for b in BINS:
    sel[b] = sorted(
        [c for c, n in L.items() if abs(n - b) <= 0.15 * b], key=lambda c: (abs(L[c] - b), c)
    )[: a.per_bin]


def timed(fn, rep=1):
    ts = []
    for _ in range(rep):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            r = fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), r


def peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m0 = torch.cuda.memory_allocated()
    with torch.no_grad():
        fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - m0) / 2**20


nbytes = lambda o: (
    sum(nbytes(v) for v in (o.values() if isinstance(o, dict) else o))
    if isinstance(o, (dict, list, tuple))
    else (o.numel() * o.element_size() if torch.is_tensor(o) else 0)
)
out = {}
if a.mode == "llm":
    from transformers import AutoModelForCausalLM

    PATH = QWEN if a.model == "qwen" else MISTRAL
    tok = AutoTokenizer.from_pretrained(PATH)
    model = AutoModelForCausalLM.from_pretrained(PATH, torch_dtype=torch.bfloat16).to("cuda").eval()
    T = lambda ids: torch.tensor([ids], device="cuda")
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    gen_kw = dict(max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
    model.generate(T(enc("hello")), **gen_kw)
    for b in BINS:
        R = {
            k: []
            for k in (
                "tokens",
                "icl_first",
                "icl_total",
                "icl_mem",
                "kv_write",
                "kv_mb",
                "kv_first",
                "kv_total",
                "kv_mem",
                "q_first",
                "q_total",
                "q_mem",
            )
        }
        for c in sel[b]:
            ds = docs[c]["datasets"][0]
            mk = lambda q: enc(
                build_prompt(
                    {"context_block": context_block(ds, docs[c]["text"]), "question": q}, tok
                )
            )
            p = mk(Q[c])
            p1 = mk("zzz placeholder question?")
            k = 0
            while k < min(len(p), len(p1)) and p[k] == p1[k]:
                k += 1
            cb = enc(chat(tok, f"Answer the question with a short phrase.\n\nQuestion: {Q[c]}"))
            R["tokens"].append(k)
            R["icl_first"].append(timed(lambda: model(input_ids=T(p)), 3)[0])
            R["icl_total"].append(timed(lambda: model.generate(T(p), **gen_kw))[0])
            R["icl_mem"].append(peak(lambda: model.generate(T(p), **gen_kw)))
            tw, o = timed(lambda: model(input_ids=T(p[:k]), use_cache=True))
            pkv = o.past_key_values
            R["kv_write"].append(tw)
            try:
                kb = sum(
                    t.numel() * t.element_size() for layer in pkv for t in (layer[0], layer[1])
                )
            except Exception:
                kb = sum(
                    t.numel() * t.element_size()
                    for t in list(pkv.key_cache) + list(pkv.value_cache)
                )
            R["kv_mb"].append(kb / 2**20)

            def first():
                model(input_ids=T(p[k:]), past_key_values=pkv, use_cache=True)
                pkv.crop(k)

            def total():
                model.generate(T(p), past_key_values=pkv, **gen_kw)
                pkv.crop(k)

            R["kv_first"].append(timed(first, 3)[0])
            R["kv_total"].append(timed(total)[0])
            R["kv_mem"].append(peak(total))
            R["q_first"].append(timed(lambda: model(input_ids=T(cb)), 3)[0])
            R["q_total"].append(timed(lambda: model.generate(T(cb), **gen_kw))[0])
            R["q_mem"].append(peak(lambda: model.generate(T(cb), **gen_kw)))
            del pkv, o
        out[b] = {k: float(np.mean(v)) for k, v in R.items()} | {"n": len(sel[b])}
        print(b, json.dumps({k: round(v, 4) for k, v in out[b].items()}), flush=True)
elif a.mode == "ga":  # Generative Adapter (Mistral-7B-Instruct-v0.2)
    from ga_eval import load_ga

    model, tok, gen = load_ga()
    box = {}
    with torch.inference_mode():
        gen("hello world")  # warm-up
    for b in BINS:
        R = {k: [] for k in ("tokens", "write", "write_mem", "adapter_mb")}
        for c in sel[b]:
            t = context_block(docs[c]["datasets"][0], docs[c]["text"])

            def fn():
                with torch.inference_mode():
                    box["l"] = gen(t)

            R["write"].append(timed(fn)[0])
            R["adapter_mb"].append(nbytes(box["l"]) / 2**20)
            R["tokens"].append(len(tok(t)["input_ids"]))
            box.clear()
            R["write_mem"].append(peak(fn))
            box.clear()
        out[b] = {k: float(np.mean(v)) for k, v in R.items()} | {"n": len(sel[b])}
        print(b, json.dumps({k: round(v, 4) for k, v in out[b].items()}), flush=True)
else:
    import generate as S  # context_level/shine/generate.py

    net, metalora, tok = S.load_model(torch.bfloat16)
    box = {}
    warm = [{"input_ids": tok("hello world", add_special_tokens=False)["input_ids"]}]
    S.make_loras(net, metalora, tok, warm)
    for b in BINS:
        R = {k: [] for k in ("tokens", "write", "write_mem", "adapter_mb")}
        for c in sel[b]:
            g = [
                {
                    "input_ids": tok(
                        context_block(docs[c]["datasets"][0], docs[c]["text"]),
                        add_special_tokens=False,
                    )["input_ids"][:4096]
                }
            ]

            def fn():
                box["l"] = S.make_loras(net, metalora, tok, g)

            R["write"].append(timed(fn)[0])
            R["adapter_mb"].append(nbytes(box["l"]) / 2**20)
            R["tokens"].append(len(g[0]["input_ids"]))
            box.clear()
            R["write_mem"].append(peak(lambda: S.make_loras(net, metalora, tok, g)))
        out[b] = {k: float(np.mean(v)) for k, v in R.items()} | {"n": len(sel[b])}
        print(b, json.dumps({k: round(v, 4) for k, v in out[b].items()}), flush=True)
json.dump(
    out,
    open(
        OUT
        / (
            f"len_{a.mode}.json"
            if a.model == "qwen" or a.mode != "llm"
            else f"len_llm_{a.model}.json"
        ),
        "w",
    ),
    indent=1,
)
