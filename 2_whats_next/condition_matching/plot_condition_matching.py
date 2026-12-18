"""Figures of the condition-matching experiment, from analyze_matching.py's matching_results.json.

Usage: plot_condition_matching.py RESULTS.json OUT_PREFIX [LORAGEN_KEY=loragen]
"""

import json, sys, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

S4 = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
INK, GRID = "#222222", "#e7e6e2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "hatch.linewidth": 0.6,
    }
)


def fin(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)
    for l in ax.get_xticklabels() + ax.get_yticklabels():
        l.set_fontweight("bold")


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(f"{name}.{e}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


LEG = dict(frameon=False, prop={"weight": "bold", "size": 7.8}, handlelength=1.4, columnspacing=1.6)
KEY = {
    "SFT": "sft",
    "T2L": "t2l",
    "DnD": "dnd",
    "LoRAGen": sys.argv[3] if len(sys.argv) > 3 else "loragen",
}
M = ["SFT", "T2L", "DnD", "LoRAGen"]

# 1 ---- matched / mismatched / uninformative
fig, ax = plt.subplots(figsize=(5.4, 2.3))
w = 0.29
cols = ["#24507f", "#8db6dc", "#d9d8d3"]
for j, (k, lab) in enumerate(
    (
        ("matched", "Matched condition"),
        ("mismatched", "Mismatched condition"),
        ("uninformative", "Uninformative text"),
    )
):
    for i, m in enumerate(M):
        v = S4[KEY[m]][k]
        if v != v:
            continue  # SFT adapters have no uninformative condition
        ax.bar(
            i + (j - 1) * w,
            v,
            w - 0.02,
            color=cols[j],
            edgecolor="white",
            lw=0.5,
            label=lab if i == 1 else None,
            zorder=3,
        )
        ax.text(
            i + (j - 1) * w,
            v + 1.3,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            zorder=6,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"),
        )
ax.axhline(
    S4["t2l"]["mean_adapter"], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2, label="Mean adapter"
)
ax.set_xticks(range(4))
ax.set_xticklabels(M)
ax.set_ylim(0, 86)
ax.set_ylabel("SNI Unseen score (%)")
fin(ax)
fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), **{**LEG, "labelspacing": 0.25})
save(fig, OUT + "_condition_fidelity")

# 2 ---- 40 x 40 cross-task matrices on seen tasks
S40 = S4["seen40"]
P = [m for m in ("SFT", "T2L", "DnD") if KEY[m] in S40]
fig, axs = plt.subplots(1, len(P), figsize=(1.9 * len(P), 2.15))
axs = np.atleast_1d(axs)
for ax, m, t in zip(axs, P, "abcd"):
    X = np.array(S40[KEY[m]]["matrix"], float)
    im = ax.imshow(X, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"({t}) {m}", fontsize=9.2, pad=3)
    ax.set_xlabel(f"diagonal best: {100 * S40[KEY[m]]['diag_is_column_max']:.1f}%", fontsize=7.4)
axs[0].set_ylabel("Condition task")
cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.012)
cb.set_label("Score (%)")
cb.ax.tick_params(length=2)
for l in cb.ax.get_yticklabels():
    l.set_fontweight("bold")
save(fig, OUT + "_cross_condition_matrix")
