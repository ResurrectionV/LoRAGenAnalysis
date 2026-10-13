"""Density curve of the controlled generalisation experiment (DBpedia, 8 classes, 254 yes/no read-out tasks, Qwen3-1.7B, rank-8 LoRA on the MLP modules).

Usage: plot_density_curve.py DBP_DIR OUT_PREFIX [--t2l]
"""

import json, re, sys, numpy as np, matplotlib

WITH_T2L = "--t2l" in sys.argv
TAG = sys.argv[2]
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.edgecolor": "#8a8984",
        "axes.linewidth": 0.8,
        "xtick.color": "#2b2b2b",
        "ytick.color": "#2b2b2b",
        "axes.labelcolor": "#2b2b2b",
        "text.color": "#2b2b2b",
    }
)
GRID, MUTED, GEN, SFT, NN, T2 = "#e7e6e2", "#6f6e69", "#eb6834", "#2b2b2b", "#2a78d6", "#1baf7a"
R = sys.argv[1].rstrip("/") + "/"
P = json.load(open(R + "prompts.json"))
D = ["10", "30", "50", "70", "98"]
N = [len(P["density"][d]) for d in D]


def by_task(rows, key):
    t = {}
    for r in rows:
        t.setdefault(r["task"], []).append(key(r))
    return np.array([np.mean(v) for v in t.values()])


out = {}
for d in D:
    E = json.load(open(R + f"lg{d}/eval.json"))
    U = [r for r in E if r["role"] == "unseen" and r["kind"] == "train templates"]
    tr = set(P["density"][d])
    S = [r for r in E if r["task"] in tr and r["kind"] == "train templates"]
    ref = json.load(open(R + f"ref_baselines_{d}.json"))
    rec = open(R + f"lg{d}/vae/recon_final.txt").read()
    o = {"tasks": len(tr)}
    for name, rows in (("unseen", U), ("trained", S)):
        b = by_task(rows, lambda r: r["bal_acc"])
        o[name] = {
            "bal": float(b.mean()),
            "ci": float(1.96 * b.std(ddof=1) / np.sqrt(len(b))),
            "dir": 100 * float(by_task(rows, lambda r: float(min(r["per_class"]) > 0.5)).mean()),
            "all90": 100 * float(by_task(rows, lambda r: r["all8"]).mean()),
            "n_tasks": len(b),
            "n_loras": len(rows),
        }
    for key, nm in (
        ("nearest", "nearest training task (yes-set)"),
        ("mean", "mean of training LoRAs"),
    ):
        rr = [r for r in ref if r["name"] == nm]
        o[key] = {
            "bal": float(by_task(rr, lambda r: r["bal_acc"]).mean()),
            "dir": 100 * float(by_task(rr, lambda r: r["dir"]).mean()),
        }
    o["recon_unseen"] = float(
        re.search(r"unseen tasks n=\d+: balanced acc +([\d.]+)", rec).group(1)
    )
    out[d] = o
    print(
        f"{d:>3s}% ({len(tr):3d} tasks) | unseen: bal {o['unseen']['bal']:.1f} "
        f"+-{o['unseen']['ci']:.1f}, all-8 right side {o['unseen']['dir']:.1f}%, all-8 >=90% "
        f"{o['unseen']['all90']:.1f}% | trained tasks: bal {o['trained']['bal']:.1f}, right side "
        f"{o['trained']['dir']:.1f}%, >=90% {o['trained']['all90']:.1f}% | nearest "
        f"{o['nearest']['bal']:.1f} | mean {o['mean']['bal']:.1f} | VAE recon of unseen "
        f"{o['recon_unseen']:.1f}"
    )
import os

T2L = {}
for d in D:
    runs = [
        f
        for f in [R + f"t2l_sft{d}/eval.json"] + [R + f"t2l_sft{d}_s{k}/eval.json" for k in (1, 2)]
        if os.path.exists(f)
    ]
    bal, dr_ = [], []
    for f in runs:
        U = [
            r
            for r in json.load(open(f))
            if r["role"] == "unseen" and r["kind"] == "train templates"
        ]
        bal.append(float(by_task(U, lambda r: r["bal_acc"]).mean()))
        dr_.append(100 * float(by_task(U, lambda r: float(min(r["per_class"]) > 0.5)).mean()))
    T2L[d] = {
        "bal": float(np.mean(bal)),
        "bal_seeds": bal,
        "dir": float(np.mean(dr_)),
        "dir_seeds": dr_,
        "n_seeds": len(runs),
    }
    out[d]["t2l"] = T2L[d]
    print(
        f"T2L {d:>3s}%: bal {T2L[d]['bal']:.1f} {[round(b, 1) for b in bal]} | all-8 right side "
        f"{T2L[d]['dir']:.1f}% {[round(b, 1) for b in dr_]}"
    )
json.dump(out, open(TAG + "_data.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.3})
x = np.array(N)
g = np.array([out[d]["unseen"]["bal"] for d in D])
ci = np.array([out[d]["unseen"]["ci"] for d in D])
ax[0].axhline(99.1, color=SFT, lw=1.0, ls=(0, (3, 2)), label="SFT LoRA of the task (99.1%)")
ax[0].plot(
    x,
    [out[d]["nearest"]["bal"] for d in D],
    color=NN,
    lw=1.4,
    marker="o",
    ms=4,
    label="Nearest training task's LoRA",
)
ax[0].plot(
    x,
    [out[d]["mean"]["bal"] for d in D],
    color=MUTED,
    lw=1.4,
    marker="o",
    ms=4,
    label="Mean of training LoRAs",
)
ax[0].fill_between(x, g - ci, g + ci, color=GEN, alpha=0.15, lw=0)
ax[0].plot(x, g, color=GEN, lw=2, marker="o", ms=5, label="LoRAGen (generated)")
t2 = np.array([T2L[d]["bal"] for d in D]) if WITH_T2L else np.array([])
ax[0].plot(x[: len(t2)], t2, color=T2, lw=2, marker="o", ms=5, label="T2L (generated)", zorder=4)
for i, (xi, v) in enumerate(zip(x, t2)):
    ax[0].text(
        xi + (8 if i == 0 else 0),
        v + (-1.0 if i == 0 else 1.5),
        f"{v:.1f}",
        ha="left" if i == 0 else "center",
        fontsize=7,
        color=T2,
    )
for i, (xi, v) in enumerate(zip(x, g)):
    ax[0].text(
        xi + (9 if i < 2 else 0),
        v + (-0.8 if i < 2 else (-5.0 if (i == 2 and WITH_T2L) else (1.6 if WITH_T2L else 2.6))),
        f"{v:.1f}",
        ha="left" if i < 2 else "center",
        fontsize=7,
        color=GEN,
    )
ax[0].set_ylim(45, 106)
ax[0].set_ylabel("Balanced accuracy (%)")
ax[0].set_title("(a) Accuracy on 20 held-out tasks", fontsize=8.6, loc="center", x=0.42)
dr = [out[d]["unseen"]["dir"] for d in D]
ax[1].plot(x, dr, color=GEN, lw=2, marker="o", ms=5, label="LoRAGen (generated)")
ax[1].plot(
    x,
    [out[d]["nearest"]["dir"] for d in D],
    color=NN,
    lw=1.4,
    marker="o",
    ms=4,
    label="Nearest training task's LoRA",
)
ax[1].plot(
    x,
    [out[d]["mean"]["dir"] for d in D],
    color=MUTED,
    lw=1.4,
    ls=(0, (3, 2)),
    marker="o",
    ms=4,
    mfc="white",
    mew=1.1,
    label="Mean of training LoRAs",
    zorder=3,
)
td = [T2L[d]["dir"] for d in D] if WITH_T2L else []
ax[1].plot(x[: len(td)], td, color=T2, lw=2, marker="o", ms=5, label="T2L (generated)", zorder=4)
for i, (xi, v) in enumerate(zip(x, td)):
    ax[1].text(
        xi + (8 if i == 0 else 0),
        v + (0 if i == 0 else 3.5),
        f"{v:.0f}",
        ha="left" if i == 0 else "center",
        va="center" if i == 0 else "baseline",
        fontsize=7,
        color=T2,
    )
for xi, v in zip(x, dr):
    ax[1].text(xi, v + 3.5, f"{v:.0f}", ha="center", fontsize=7, color=GEN)
ax[1].set_ylim(-4, 108 if WITH_T2L else 100)
ax[1].set_ylabel("Success rate (%)")
ax[1].set_title("(b) Exact Combination Success Rate", fontsize=8.6, loc="center", x=0.42)
for a in ax:
    a.set_xticks(x)
    a.set_xticklabels([f"{n}\n({d}%)" for n, d in zip(N, D)], fontsize=7.2)
    a.set_xlabel("Training tasks")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    [l.set_fontweight("bold") for l in a.get_xticklabels() + a.get_yticklabels()]
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.tick_params(length=3, width=0.7)
h, l = ax[0].get_legend_handles_labels()
order = [
    l.index(k)
    for k in (("T2L (generated)",) if WITH_T2L else ())
    + (
        "LoRAGen (generated)",
        "Nearest training task's LoRA",
        "Mean of training LoRAs",
        "SFT LoRA of the task (99.1%)",
    )
]
if WITH_T2L:  # two centred rows: 3 entries on top, 2 below
    kw = dict(
        loc="upper center",
        frameon=False,
        prop={"weight": "bold", "size": 7.4},
        columnspacing=1.6,
        handlelength=1.8,
    )
    fig.add_artist(
        fig.legend(
            [h[i] for i in order[:3]],
            [l[i] for i in order[:3]],
            ncol=3,
            bbox_to_anchor=(0.5, 1.09),
            **kw,
        )
    )
    fig.legend(
        [h[i] for i in order[3:]],
        [l[i] for i in order[3:]],
        ncol=2,
        bbox_to_anchor=(0.5, 1.03),
        **kw,
    )
else:
    fig.legend(
        [h[i] for i in order],
        [l[i] for i in order],
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        prop={"weight": "bold", "size": 7.4},
        columnspacing=1.6,
        handlelength=1.8,
    )
fig.savefig(TAG + ".png", dpi=300, bbox_inches="tight")
fig.savefig(TAG + ".pdf", bbox_inches="tight")
