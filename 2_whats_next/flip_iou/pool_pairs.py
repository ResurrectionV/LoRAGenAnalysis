"""Weights vs behaviour on the seen-task benchmark (full test sets of ART / PIQA / ECQA / e-SNLI, lenient answer extraction).

Usage: pool_pairs.py GRAM.npz LIST.json
"""

import glob
from flip_common import *

G = np.load(sys.argv[1])["G"]
Lst = J(sys.argv[2])
dn = np.sqrt(np.diag(G))
COS = G / np.outer(dn, dn)
gix = {x["name"]: i for i, x in enumerate(Lst)}
MN = {"member": "SFT", "dnd": "DnD", "t2l": "T2L", "loragen": "LoRAGen"}
rng = np.random.default_rng(0)
res = {}
npz = {}
for ds in ["art", "piqa", "ecqa", "esnli"]:
    ans = {}
    gold = None
    for f in sorted(glob.glob(TEXT_DIR + f"{ds}/*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        k = os.path.basename(f)[:-6]
        gold = np.array([r["gold"] for r in rows])
        ans[k] = np.array(
            [
                (
                    extract_nli_lenient(r["out"])
                    if ds == "esnli"
                    else extract_mc_lenient(r["out"], 5 if ds == "ecqa" else 2)
                )
                or "_"
                for r in rows
            ]
        )
    names = [k for k in ans if k != "base"]
    kind = np.array([MN[k.split("__")[0]] for k in names])
    gi = np.array([gix[f"{MN[k.split('__')[0]]}|{ds}|{k.split('__')[1]}"] for k in names])
    C = np.array([ans[k] == gold for k in names])
    b = ans["base"] == gold
    P = pair_mats(C, b)
    A = np.array([ans[k] for k in names])
    n = len(names)
    iu = np.triu_indices(n, 1)
    AA = np.array([[(A[i] == A[j]).mean() for j in range(n)] for i in range(n)])
    Wc = COS[np.ix_(gi, gi)]
    acc = 100 * C.mean(1)
    da = np.abs(acc[:, None] - acc[None])
    pk = np.array([f"{min(kind[i], kind[j])}-{max(kind[i], kind[j])}" for i, j in zip(*iu)])
    o = dict(
        n_items=int(len(b)),
        base_acc=100 * b.mean(),
        acc={m: [float(acc[kind == m].mean()), float(acc[kind == m].std())] for m in MN.values()},
        pairs={},
    )
    for p in sorted(set(pk)):
        s = pk == p
        o["pairs"][p] = dict(
            n=int(s.sum()),
            dw_cos=float(Wc[iu][s].mean()),
            answer_agree=float(AA[iu][s].mean()),
            correct_agree=float(P["agree"][iu][s].mean()),
            flip_iou=float(P["fiou"][iu][s].mean()),
            error_iou=float(P["eiou"][iu][s].mean()),
            abs_dacc=float(da[iu][s].mean()),
        )
    o["rho_cos_flipiou_all_pairs"] = rho(Wc[iu], P["fiou"][iu])
    o["rho_cos_answer_agree_all_pairs"] = rho(Wc[iu], AA[iu])
    ng = pk != "SFT-SFT"
    o["rho_cos_flipiou_excl_member_pairs"] = rho(Wc[iu][ng], P["fiou"][iu][ng])
    same = da[iu] <= 0.5
    o["same_acc_pairs(|dacc|<=0.5pt)"] = dict(
        n=int(same.sum()),
        flip_iou=q(P["fiou"][iu][same]),
        answer_agree=q(AA[iu][same]),
        dw_cos=q(Wc[iu][same]),
    )
    # nearest member for each generated adapter (Zeng): weights and behaviour
    mem = kind == "SFT"
    o["nearest_member"] = {}
    for m in ("SFT", "DnD", "T2L", "LoRAGen"):
        I = np.where(kind == m)[0]
        f = lambda M: float(
            np.mean([np.max([M[i, j] for j in np.where(mem)[0] if j != i]) for i in I])
        )
        o["nearest_member"][m] = dict(
            n=int(len(I)),
            acc=float(acc[I].mean()),
            max_dw_cos=f(Wc),
            max_flip_iou=f(P["fiou"]),
            max_answer_agree=f(AA),
            max_error_iou=f(P["eiou"]),
        )
    res[ds] = o
    npz[ds] = np.stack([Wc[iu], P["fiou"][iu], AA[iu], da[iu], P["agree"][iu]])
    npz[ds + "_kind"] = pk
    print(
        f"{ds:6s} n={len(b)} base {o['base_acc']:.1f} | "
        + " | ".join(
            f"{p}: cos {v['dw_cos']:.3f} ans-agree {v['answer_agree']:.3f} FlipIoU "
            f"{v['flip_iou']:.3f} |dacc| {v['abs_dacc']:.2f}"
            for p, v in o["pairs"].items()
            if p in ("SFT-SFT", "SFT-T2L", "LoRAGen-SFT", "DnD-SFT", "T2L-T2L", "LoRAGen-T2L")
        )
    )
    same_iou = o["same_acc_pairs(|dacc|<=0.5pt)"]["flip_iou"]
    print(
        f"          rho(cos, FlipIoU) all pairs {o['rho_cos_flipiou_all_pairs']:.3f}, "
        f"excluding member-member {o['rho_cos_flipiou_excl_member_pairs']:.3f}; "
        f"same-acc pairs n={same.sum()} FlipIoU p5/p50/p95 "
        f"{same_iou['p5']:.3f}/{same_iou['p50']:.3f}/{same_iou['p95']:.3f}"
    )
    if ds == "esnli":  # Flip IoU of fixed adapter pairs measured on random subsets of the test set
        I = np.where(mem)[0]
        prs = [(I[i], I[j]) for i in range(len(I)) for j in range(i + 1, len(I))]
        sel = [prs[k] for k in rng.choice(len(prs), 60, replace=False)]
        fl = C != b
        v = {}
        for nsub in (50, 100, 200, 500, 1000, 3000, len(b)):
            vals = np.array(
                [
                    [
                        iou(fl[i][s], fl[j][s])
                        for s in [
                            rng.choice(len(b), nsub, replace=False)
                            for _ in range(40 if nsub < len(b) else 1)
                        ]
                    ]
                    for i, j in sel
                ]
            )
            ag = np.array(
                [
                    [
                        (C[i][s] == C[j][s]).mean()
                        for s in [
                            rng.choice(len(b), nsub, replace=False)
                            for _ in range(40 if nsub < len(b) else 1)
                        ]
                    ]
                    for i, j in sel
                ]
            )
            v[nsub] = dict(
                mean_iou=float(np.nanmean(vals)),
                sd_over_subsets=float(np.nanmean(np.nanstd(vals, 1))),
                p5=float(np.nanpercentile(vals, 5)),
                p95=float(np.nanpercentile(vals, 95)),
                mean_agree=float(ag.mean()),
                sd_agree=float(ag.std(1).mean()),
            )
            print(
                f"n={nsub:5d} member-member Flip IoU {v[nsub]['mean_iou']:.3f} +- "
                f"{v[nsub]['sd_over_subsets']:.3f} (5-95%: "
                f"{v[nsub]['p5']:.3f}-{v[nsub]['p95']:.3f}) agreement "
                f"{v[nsub]['mean_agree']:.3f} +- {v[nsub]['sd_agree']:.3f}"
            )
        json.dump(
            dict(
                task="esnli",
                pairs="60 random pairs of pool members (consecutive checkpoints, dW cos 0.99)",
                subsets_per_size=40,
                by_n=v,
            ),
            open(OUT + "flip_iou_vs_n.json", "w"),
            indent=1,
        )
json.dump(res, open(OUT + "pool_pairs.json", "w"), indent=1)
np.savez_compressed(OUT + "pool_pairs.npz", **npz)
