"""Condition-adapter matching on the 36 unseen SNI tasks and the 40 x 40 matrix on seen tasks, from the
result files of eval_engine.py.

Usage: analyze_matching.py [GENERATORS=dnd,t2l,loragen]
"""

import json, os, re, string, sys
import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level/sni")
)
from sni_common import SNI_DIR as W, read_list as rd

E = f"{W}/eval"
U = rd("unseen36")
S40 = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen40.txt")) if l.strip()]
M = (sys.argv[1] if len(sys.argv) > 1 else "dnd,t2l,loragen").split(",")
_c = {}


def J(name):
    if name not in _c:
        f = f"{E}/{name}.json"
        _c[name] = json.load(open(f)) if os.path.isfile(f) else None
    return _c[name]


def mn(name, suite):
    j = J(name)
    return j["suites"][suite]["main"] if j and suite in j["suites"] else np.nan


def per(name, suite):
    j = J(name)
    return np.array(j["suites"][suite]["per_item"]) if j and suite in j["suites"] else None


def txt(name, suite):
    f = f"{E}/text/{name}/{suite.replace(':', '__')}.json"
    return json.load(open(f)) if os.path.isfile(f) else None


def boot(d, n=10000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return (
        float(d.mean()),
        float(np.percentile(b, 2.5)),
        float(np.percentile(b, 97.5)),
        int((d > 0).sum()),
        len(d),
    )


def matrix(m, nc):
    C = np.full((nc, len(U), len(U)), np.nan)
    for i in range(nc):
        for a, s in enumerate(U):
            for b, t in enumerate(U):
                C[i, a, b] = mn(f"sni_cross/{m}/c{i}/{s}", f"sni:{t}")
    return C


def stats(Cm, uninf, meanad, base):
    di = np.diag(Cm)
    mis = np.array([np.nanmean(np.delete(Cm[:, b], b)) for b in range(len(U))])
    rank, ismax = [], []
    for b in range(len(U)):
        col = Cm[:, b]
        d = col[b]
        rank.append(1 + np.sum(col > d) + 0.5 * (np.sum(col == d) - 1))
        ismax.append(bool(d >= np.nanmax(col)))
    return dict(
        matched=float(np.nanmean(di)),
        mismatched=float(np.nanmean(mis)),
        uninformative=float(np.nanmean(uninf)),
        mean_adapter=float(np.nanmean(meanad)),
        base=float(np.nanmean(base)),
        diff_matched_mismatched=boot(di - mis),
        diff_matched_uninformative=boot(di - np.asarray(uninf)),
        diff_matched_mean_adapter=boot(di - np.asarray(meanad)),
        diag_is_column_max=float(np.mean(ismax)),
        diag_mean_rank=float(np.mean(rank)),
        chance_rank=(len(U) + 1) / 2,
    )


_pun = str.maketrans("", "", string.punctuation)
norm = lambda s: re.sub(r"\s+", " ", s.strip().lower().translate(_pun))


def behaviour(m, nc=3):
    """Flip = an item whose correctness differs from the base model (correct = per-item score >= 50). Flip IoU of two adapters = IoU of
    their flip sets; agreement = share of items with the same normalised output text."""
    res = {k: [] for k in ["iou_mm", "agree_mm", "iou_un", "agree_un", "iou_cc", "agree_cc"]}
    for t in U:
        b = per("base", f"sni:{t}")
        if b is None:
            continue
        b = b >= 50
        acc = {k: [] for k in res}

        def pair(n1, n2):
            p1, p2, t1, t2 = (
                per(n1, f"sni:{t}"),
                per(n2, f"sni:{t}"),
                txt(n1, f"sni:{t}"),
                txt(n2, f"sni:{t}"),
            )
            if p1 is None or p2 is None or t1 is None or t2 is None:
                return None
            f1, f2 = (p1 >= 50) != b, (p2 >= 50) != b
            u = (f1 | f2).sum()
            return (
                (f1 & f2).sum() / u if u else np.nan,
                float(np.mean([norm(x) == norm(y) for x, y in zip(t1, t2)])),
            )

        for i in range(nc):
            me = f"sni_cross/{m}/c{i}/{t}"
            for s in U:
                if s != t:
                    r = pair(me, f"sni_cross/{m}/c{i}/{s}")
                    if r:
                        acc["iou_mm"].append(r[0])
                        acc["agree_mm"].append(r[1])
            for u_ in range(10):
                r = pair(me, f"sni_uninf/{m}/u{u_}")
                if r:
                    acc["iou_un"].append(r[0])
                    acc["agree_un"].append(r[1])
            for i2 in range(i + 1, nc):
                r = pair(me, f"sni_cross/{m}/c{i2}/{t}")
                if r:
                    acc["iou_cc"].append(r[0])
                    acc["agree_cc"].append(r[1])
        for k in res:
            if acc[k]:
                res[k].append(np.nanmean(acc[k]))
    return {k: float(np.nanmean(v)) if v else float("nan") for k, v in res.items()}


R = {"tasks": U}
baseU = [mn("base", f"sni:{t}") for t in U]
meanU = [mn("mean_adapter", f"sni:{t}") for t in U]
for m in M + ["sft"]:
    C = matrix(m, 1 if m == "sft" else 3)
    Cm = np.nanmean(C, 0)
    un = (
        [np.nanmean([mn(f"sni_uninf/{m}/u{u_}", f"sni:{t}") for u_ in range(10)]) for t in U]
        if m != "sft"
        else [np.nan] * len(U)
    )
    r = stats(Cm, un, meanU, baseU)
    r["matrix"] = Cm.tolist()
    if m != "sft":
        r["behaviour"] = behaviour(m)
    R[m] = r
    d = r["diff_matched_mismatched"]
    print(
        f"{m:8s} matched {r['matched']:.2f} | mismatched {r['mismatched']:.2f} | uninformative "
        f"{r['uninformative']:.2f} | mean adapter {r['mean_adapter']:.2f} | base {r['base']:.2f} "
        f"| "
        f"matched - mismatched {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | diagonal = column max "
        f"{100 * r['diag_is_column_max']:.1f}% | mean rank {r['diag_mean_rank']:.2f} (chance "
        f"{r['chance_rank']:.1f})"
    )

# 40 x 40 matrix on seen tasks: row = task whose adapter is used, column = task it is evaluated on
R["seen40"] = {"tasks": S40}
n = len(S40)
for m in ["sft"] + M:
    X = np.array([[mn(f"sni_cross_seen/{m}/{s}", f"sni:{t}") for t in S40] for s in S40], float)
    if np.isnan(X).any():
        continue
    best = float(np.mean(X.argmax(0) == np.arange(n)))
    rank = float(np.mean([(X[:, j] > X[j, j]).sum() + 1 for j in range(n)]))
    R["seen40"][m] = dict(
        matrix=X.tolist(),
        matched=float(np.diag(X).mean()),
        mismatched=float(X[~np.eye(n, dtype=bool)].mean()),
        diag_is_column_max=best,
        diag_mean_rank=rank,
    )
    print(
        f"seen40 {m:8s} matched {R['seen40'][m]['matched']:.2f} | mismatched "
        f"{R['seen40'][m]['mismatched']:.2f} | diagonal = column max {100 * best:.1f}% | "
        f"mean rank {rank:.1f} of {n}"
    )
json.dump(R, open(f"{W}/matching_results.json", "w"), indent=1)
