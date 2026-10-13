"""Task-level efficiency figure.

Usage: plot_taskscale.py FLOPS_DIR OUT_PREFIX
"""

import json, sys, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.8,
        "axes.edgecolor": "#8a8984",
        "axes.linewidth": 0.8,
        "xtick.color": "#1a1a1a",
        "ytick.color": "#1a1a1a",
        "axes.labelcolor": "#1a1a1a",
        "text.color": "#1a1a1a",
        "xtick.labelcolor": "#1a1a1a",
        "ytick.labelcolor": "#1a1a1a",
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelpad": 1.5,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "axes.titlepad": 3,
        "hatch.linewidth": 0.7,
    }
)
GRID = "#e7e6e2"
C = {"SFT": "#2b2b2b", "T2L": "#2a78d6", "LoRAGen": "#eb6834", "DnD": "#1baf7a"}
F = sys.argv[1].rstrip("/") + "/"
OUT = sys.argv[2]
S = json.load(open(F + "sft_flops_250.json"))
T = S["tasks"]
P = S["per_task"]
g = lambda n: json.load(open(F + n + ".json"))
t2l_step = g("t2l_train")["mean_per_step"]
vae_step = g("lg_vae")["mean_per_step"]
diff_step = g("lg_diff")["mean_per_step"]
dnd_step = g("dnd_train")["mean_per_step"]
gen = {
    "T2L": g("t2l_gen")["total"] / 220,
    "LoRAGen": g("lg_gen")["total"] / 220,
    "DnD": g("dnd_gen")["total"] / 220,
}
Ns = [50, 100, 150, 200, 250]
rows = {}
for N in Ns:
    sft = sum(P[t]["sft"] for t in T[:N])
    pool = sft + sum(P[t]["collect"] for t in T[:N])
    rows[N] = {
        "SFT": {"train": sft},
        "T2L": {"train": t2l_step * 30000 * N / 220, "gen": gen["T2L"] * N},
        "LoRAGen": {
            "pool": pool,
            "train": vae_step * 15660 * N / 220 + diff_step * 40000,
            "gen": gen["LoRAGen"] * N,
        },
        "DnD": {"pool": pool, "train": dnd_step * 4 * 250, "gen": gen["DnD"] * N},
    }
MK = {"T2L": "o", "LoRAGen": "o", "DnD": "o"}


def draw(out):
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(5.9, 2.25), gridspec_kw={"width_ratios": [1.15, 1.2], "wspace": 0.27}
    )
    G = ["T2L", "LoRAGen", "DnD"]
    M = ["SFT"] + G
    # (a) generator training FLOPs as a share of training one SFT LoRA per task on the same N tasks: a trend over N -> lines
    ax.axhline(100, color=C["SFT"], lw=1.3, ls=(0, (4, 2)), zorder=2)
    ax.text(Ns[0], 115, "SFT: one LoRA per task (100%)", ha="left", va="bottom", fontsize=6.8)
    for m in G:
        v = [100 * rows[N][m]["train"] / rows[N]["SFT"]["train"] for N in Ns]
        ax.plot(
            Ns,
            v,
            color=C[m],
            lw=2.0,
            marker=MK[m],
            ms=5,
            mec="white",
            mew=0.9,
            zorder=3,
            clip_on=False,
        )
        ax.text(
            Ns[-1],
            v[-1] * 1.22,
            f"{v[-1]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=C[m],
        )
        ax.text(
            Ns[0],
            v[0] * (1.22 if m != "T2L" else 0.74),
            f"{v[0]:.1f}%",
            ha="center",
            va="bottom" if m != "T2L" else "top",
            fontsize=6.2,
            color=C[m],
        )
    ax.set_yscale("log")
    ax.set_ylim(0.3, 250)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["$\\mathbf{10^{0}}$", "$\\mathbf{10^{1}}$", "$\\mathbf{10^{2}}$"])
    ax.set_xlim(22, 268)
    ax.set_xticks(Ns)
    ax.set_xlabel("Number of SNI tasks")
    ax.set_ylabel("Training FLOPs (% of SFT)")
    ax.set_title("(a) Training cost relative to SFT", fontsize=8.8, loc="center", x=0.42)
    # (b) marginal cost of one new task: SFT trains one more LoRA (hatched = training), a trained generator runs one generation pass (solid)
    per = {"SFT": rows[250]["SFT"]["train"] / 250, **{m: gen[m] for m in G}}
    for mi, m in enumerate(M):
        if m == "SFT":
            bx.bar(
                mi,
                per[m],
                0.62,
                color="#d9d8d4",
                edgecolor=C[m],
                hatch="////",
                linewidth=0.9,
                zorder=3,
            )
        else:
            bx.bar(mi, per[m], 0.62, color=C[m], zorder=3)
        bx.text(
            mi,
            per[m] * 1.5,
            f"{per[m]:.1e}".replace("e+", "e"),
            ha="center",
            va="bottom",
            fontsize=6.4,
        )
    bx.set_yscale("log")
    bx.set_ylim(3e9, 4e17)
    bx.set_xticks(range(4))
    bx.set_xticklabels(M)
    bx.set_ylabel("FLOPs for one new task")
    bx.set_title("(b) Marginal cost of a new task", fontsize=8.8, loc="center", x=0.42)
    yb = 6e14
    bx.plot(
        [0.72, 0.72, 3.28, 3.28],
        [yb / 2.2, yb, yb, yb / 2.2],
        color="#1a1a1a",
        lw=0.9,
        clip_on=False,
    )
    bx.text(2, yb * 1.5, "single forward pass", ha="center", va="bottom", fontsize=6.4)
    fig.legend(
        [Patch(facecolor="#d9d8d4", edgecolor=C["SFT"], hatch="////")]
        + [Patch(facecolor=C[m]) for m in G],
        M,
        frameon=False,
        prop={"size": 7.4, "weight": "bold"},
        loc="lower center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=4,
        handlelength=1.4,
        columnspacing=1.6,
        borderaxespad=0,
    )
    for a_ in (ax, bx):
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        a_.grid(axis="y", color=GRID, lw=0.6)
        a_.set_axisbelow(True)
        a_.tick_params(length=3, width=0.7)
        a_.minorticks_off()
    bx.tick_params(
        axis="x", length=3, pad=1.0
    )  # method names centred on the height of (a)'s tick labels + axis title
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


draw(OUT)
json.dump({str(N): v for N, v in rows.items()}, open(OUT + "_data.json", "w"), indent=1)
