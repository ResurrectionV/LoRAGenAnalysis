"""Shared helpers of the Flip IoU / prediction-agreement analyses.
Flip set of an adapter = test items whose correctness differs from the base model. Flip IoU of two adapters = IoU of their flip sets.
Raw outputs come from 1_what_works/task_level/eval/eval_adapters.py --textdir (TEXT_DIR/<task>/{base, member__*, dnd__*, t2l__*, loragen__*}.jsonl)."""
import json, os, sys, numpy as np
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../1_what_works/task_level/eval"))
from tasks import extract_mc_lenient, extract_nli_lenient      # the answer extraction of the task-level table
J = lambda p: json.load(open(p))
TEXT_DIR = os.environ.get("TEXT_DIR", "results/task_level/text").rstrip("/") + "/"
OUT = os.environ.get("FLIP_OUT", "results/flip_iou").rstrip("/") + "/"; os.makedirs(OUT, exist_ok=True)
def pair_mats(C, b):
    """C [N, n] bool correctness of N adapters on n items, b [n] bool base correctness -> dict of [N, N] matrices:
    agree (share of items with equal correctness), fiou (Flip IoU, nan if no item flipped by either), eiou (IoU of wrong items, nan if no error), union (size of the flip union)."""
    C = C.astype(np.float64); n = C.shape[1]; agree = (C @ C.T + (1 - C) @ (1 - C).T) / n
    F = (C != b.astype(np.float64)[None]).astype(np.float64); it = F @ F.T; un = F.sum(1)[:, None] + F.sum(1)[None] - it
    E = 1 - C; ie = E @ E.T; ue = E.sum(1)[:, None] + E.sum(1)[None] - ie
    with np.errstate(invalid="ignore", divide="ignore"): fiou = np.where(un > 0, it / un, np.nan); eiou = np.where(ue > 0, ie / ue, np.nan)
    return dict(agree=agree, fiou=fiou, eiou=eiou, union=un)
def auc(score, pos):
    """ROC AUC of `score` for the boolean labels `pos` (ties get mid-ranks); nan if one class is empty."""
    pos = np.asarray(pos, bool); n1 = pos.sum(); n0 = (~pos).sum()
    if n1 == 0 or n0 == 0: return float("nan")
    r = rankdata(score); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def rho(a, b):
    m = np.isfinite(a) & np.isfinite(b); return float(spearmanr(a[m], b[m])[0]) if m.sum() > 2 else float("nan")
def boot(v, n=5000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; rng = np.random.default_rng(seed); bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def q(v, ps=(5, 25, 50, 75, 95)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; return {f"p{p}": float(np.percentile(v, p)) for p in ps} | {"mean": float(v.mean()), "n": int(len(v))}
def iou(a, b):
    u = (a | b).sum(); return (a & b).sum() / u if u else np.nan
