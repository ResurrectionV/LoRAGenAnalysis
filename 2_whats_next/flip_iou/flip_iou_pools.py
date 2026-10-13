"""Flip IoU on the seen-task benchmark (full test sets of ART / PIQA / ECQA / e-SNLI, lenient answer extraction)."""

import glob, itertools
from flip_common import *

T = TEXT_DIR
out = {}
for ds in ["art", "piqa", "ecqa", "esnli"]:

    def corr(f):
        rows = [json.loads(l) for l in open(f)]
        return np.array(
            [
                (
                    extract_nli_lenient(r["out"])
                    if ds == "esnli"
                    else extract_mc_lenient(r["out"], 5 if ds == "ecqa" else 2)
                )
                == r["gold"]
                for r in rows
            ]
        )

    C = {os.path.basename(f)[:-6]: corr(f) for f in sorted(glob.glob(T + ds + "/*.jsonl"))}
    b = C["base"]
    F = {k: v != b for k, v in C.items() if k != "base"}
    iou = lambda x, y: (F[x] & F[y]).sum() / max((F[x] | F[y]).sum(), 1)
    mem = [k for k in F if k.startswith("member")]
    res = {
        "n": int(len(b)),
        "base_acc": 100 * b.mean(),
        "member_acc": 100 * np.mean([C[k].mean() for k in mem]),
        "member_vs_member": float(np.mean([iou(x, y) for x, y in itertools.combinations(mem, 2)])),
        "member_flip_frac": float(np.mean([F[k].mean() for k in mem])),
    }
    for g in ["dnd", "t2l", "loragen"]:
        gs = [k for k in F if k.startswith(g + "__")]
        res[g] = {
            "acc": 100 * np.mean([C[k].mean() for k in gs]),
            "flip_frac": float(np.mean([F[k].mean() for k in gs])),
            "vs_members_mean": float(np.mean([iou(x, m) for x in gs for m in mem])),
            "max_vs_members": float(np.mean([max(iou(x, m) for m in mem) for x in gs])),
            "sample_vs_sample": float(
                np.mean([iou(x, y) for x, y in itertools.combinations(gs, 2)])
            ),
        }
    for g1, g2 in [("t2l", "loragen"), ("dnd", "t2l"), ("dnd", "loragen")]:
        res[f"{g1}_vs_{g2}"] = float(
            np.mean(
                [
                    iou(x, y)
                    for x in F
                    if x.startswith(g1 + "__")
                    for y in F
                    if y.startswith(g2 + "__")
                ]
            )
        )
    out[ds] = res
    print(
        f"\n== {ds}: {res['n']} items | base {res['base_acc']:.1f} | pool members "
        f"{res['member_acc']:.1f} (flip {100*res['member_flip_frac']:.0f}% of items) | member vs "
        f"member IoU {res['member_vs_member']:.3f}"
    )
    for g in ["dnd", "t2l", "loragen"]:
        r = res[g]
        print(
            f"   {g:8s} acc {r['acc']:5.1f} flips {100*r['flip_frac']:4.0f}% | IoU with members: "
            f"mean {r['vs_members_mean']:.3f} max {r['max_vs_members']:.3f} | sample vs sample "
            f"{r['sample_vs_sample']:.3f}"
        )
    print(
        f"   t2l vs loragen {res['t2l_vs_loragen']:.3f} | dnd vs t2l {res['dnd_vs_t2l']:.3f} | "
        f"dnd vs loragen {res['dnd_vs_loragen']:.3f}"
    )
json.dump(out, open(OUT + "flip_iou_pools.json", "w"), indent=1)
