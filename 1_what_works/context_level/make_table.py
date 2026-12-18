"""Collect the context-level table: answer F1 (%) on SQuAD (10,570 questions / 2,067 contexts), MuSiQue (2,417 / 2,417) and SQuAD-N (2,000 / 2,000)."""

import glob
from qa_common import *

EXP = {"squad": 10570, "musique": 2417, "squad_n": 2000}
SUB = set(json.load(open(DATA / "squad_n_ids.json")))


def f1(rows):
    return (100 * sum(r["f1"] for r in rows) / len(rows), len(rows)) if rows else (None, 0)


def parts(pattern):
    return [
        r for f in sorted(glob.glob(str(RESULTS / "parts" / pattern))) for r in json.load(open(f))
    ]


def res(name):
    p = RESULTS / name
    return json.load(open(p))["rows"] if p.exists() else []


def shine(ds):  # SHINE answers every SQuAD-N question; the table uses the 2,000-question subset
    rows = [
        r
        for f in sorted(glob.glob(str(SHINE_RUN / "results/*.json")))
        for r in json.load(open(f))
        if r["dataset"] == ds
    ]
    return [r for r in rows if ds != "squad_n" or r["id"] in SUB]


def best_k(model):
    sc = {}
    for k in (1, 2, 3, 5, 10, 20):
        v = [
            json.load(open(RESULTS / f"{model}_rag_k{k}_val_{ds}.json"))["summary"]["f1"]
            for ds in DATASETS
            if (RESULTS / f"{model}_rag_k{k}_val_{ds}.json").exists()
        ]
        if len(v) == 3:
            sc[k] = sum(v) / 3
    return max(sc, key=sc.get)


T = {}
for m in ("mistral", "qwen"):
    k = best_k(m)
    T[(m, "In-Context")] = {ds: f1(res(f"{m}_icl_test_{ds}.json")) for ds in DATASETS}
    T[(m, f"RAG (k={k})")] = {ds: f1(res(f"{m}_rag_k{k}_test_{ds}.json")) for ds in DATASETS}
    T[(m, "Context Distillation (28 q.)")] = {
        ds: f1(parts(f"{m}_cd_s50_test_{ds}.block_*.json")) for ds in DATASETS
    }
    T[(m, "Context Distillation (300 q.)")] = {
        ds: f1(parts(f"{m}_cd300_s150_test_{ds}.block_*.json")) for ds in DATASETS
    }
T[("mistral", "Gen Adapter")] = {
    ds: f1(parts(f"mistral_ga_test_{ds}.*of*.json")) for ds in DATASETS
}
T[("qwen", "SHINE")] = {ds: f1(shine(ds)) for ds in DATASETS}
for (m, name), row in T.items():
    cells = [
        (
            "  --  "
            if row[ds][0] is None
            else f"{row[ds][0]:6.2f}" + ("" if row[ds][1] == EXP[ds] else f" ({row[ds][1]} q)")
        )
        for ds in DATASETS
    ]
    avg = (
        sum(row[ds][0] for ds in DATASETS) / 3
        if all(row[ds][0] is not None for ds in DATASETS)
        else None
    )
    print(
        f"{m:8s} {name:30s} SQuAD {cells[0]} | MuSiQue {cells[1]} | SQuAD-N {cells[2]} | Avg "
        + ("--" if avg is None else f"{avg:.2f}")
    )
