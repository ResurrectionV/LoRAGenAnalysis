"""Context-level cost versus context length (batch size 1, bf16, one GPU).

Usage: plot_context_efficiency.py EFF_DIR OUT_PREFIX
"""

import json, sys, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.edgecolor": "#8a8984",
        "axes.linewidth": 0.8,
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
        "axes.labelcolor": "#2b2b2b",
        "text.color": "#2b2b2b",
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelpad": 1.5,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "axes.titlepad": 3,
    }
)
GRID, MUTED, ICL, KV, AD = "#e7e6e2", "#6f6e69", "#2b2b2b", "#2a78d6", "#eb6834"
E = sys.argv[1].rstrip("/") + "/"
OUT = sys.argv[2]
# last two numbers: measured context-distillation seconds per context (28 questions / 50 steps, 300 questions / 150 steps)
ROWS = [
    ("Qwen3-8B", "len_llm.json", "len_shine.json", "SHINE", 4.1, 14.8),
    ("Mistral-7B", "len_llm_mistral.json", "len_ga.json", "Generative Adapter", 4.2, 15.4),
]


def row(ax, name, fa, fs, gname, cd28, cd300, titles=True, tag=""):
    A = json.load(open(E + fa))
    S = json.load(open(E + fs))
    B = sorted(A, key=int)
    x = np.array([A[b]["tokens"] for b in B])
    xs = np.array([S[b]["tokens"] for b in B])
    g = lambda D, k: np.array([D[b][k] for b in B])
    T = lambda s: s if titles else None
    ax[0].axhline(cd300, color=MUTED, lw=1, ls=(0, (3, 2)))
    ax[0].text(x[-1], cd300 * 1.25, "Distillation, 300 q.", ha="right", fontsize=6.6, color=MUTED)
    ax[0].axhline(cd28, color=MUTED, lw=1, ls=(0, (1, 1.5)))
    ax[0].text(x[-1], cd28 * 0.62, "Distillation, 28 q.", ha="right", fontsize=6.6, color=MUTED)
    ax[0].plot(x, g(A, "kv_write"), color=KV, lw=1.8, marker="s", ms=3.5, label="KV cache")
    ax[0].plot(
        xs,
        g(S, "write"),
        color=AD,
        lw=1.8,
        marker="o",
        ms=3.5,
        label=f"Adapter ({gname if len(gname) < 8 else 'GA'})",
    )
    ax[0].set_yscale("log")
    ax[0].set_ylim(0.012, 40)
    ax[0].set_ylabel((f"{name}\n" if tag else "") + "Seconds per context")
    ax[1].plot(
        x, 1000 * g(A, "icl_first"), color=ICL, lw=1.8, marker="^", ms=3.5, label="In-context"
    )
    ax[1].plot(x, 1000 * g(A, "kv_first"), color=KV, lw=1.8, marker="s", ms=3.5, label="KV cache")
    ax[1].plot(x, 1000 * g(A, "q_first"), color=AD, lw=1.8, marker="o", ms=3.5, label="Adapter")
    ax[1].set_ylabel("Time to first token (ms)")
    ax[1].set_ylim(0, 245)
    run_icl = g(A, "icl_mem")
    run_kv = g(A, "kv_mb") + g(A, "kv_mem")
    run_ad = g(S, "adapter_mb") + g(A, "q_mem")
    top = 1.09 * max(run_icl.max(), run_ad.max())
    topc = 1.16 * max(
        g(A, "kv_mb").max(), g(S, "adapter_mb").max()
    )  # (c) has its own y range: nothing stored exceeds the KV cache
    ax[2].plot(x, np.zeros(len(x)), color=ICL, lw=1.8, marker="^", ms=3.5, label="In-context")
    ax[2].plot(x, g(A, "kv_mb"), color=KV, lw=1.8, marker="s", ms=3.5, label="KV cache")
    ax[2].plot(xs, g(S, "adapter_mb"), color=AD, lw=1.8, marker="o", ms=3.5, label="Adapter")
    ax[2].set_ylabel("Stored per context (MB)")
    ax[2].set_ylim(-0.023 * topc, topc)
    ax[2].text(
        x[-1],
        g(A, "kv_mb")[-1] + 0.025 * topc,
        f"{g(A, 'kv_mb')[-1]:.0f}",
        ha="right",
        fontsize=6.8,
        color=KV,
    )
    ax[2].text(
        xs[2 if g(S, "adapter_mb")[5] > 300 else 5],
        g(S, "adapter_mb")[5] + 0.03 * topc,
        f"{g(S, 'adapter_mb')[5]:.0f}",
        ha="center",
        fontsize=6.8,
        color=AD,
    )
    ax[3].plot(x, run_icl, color=ICL, lw=1.8, marker="^", ms=3.5, label="In-context")
    ax[3].plot(x, run_kv, color=KV, lw=1.8, marker="s", ms=3.5, label="KV cache")
    ax[3].plot(x, run_ad, color=AD, lw=1.8, marker="o", ms=3.5, label="Adapter")
    ax[3].set_ylabel("Peak GPU memory (MB)")
    ax[3].set_ylim(-0.023 * top, top)
    for v, c in ((run_icl[-1], ICL), (run_kv[-1], KV)):
        ax[3].text(x[-1], v + 0.025 * top, f"{v:.0f}", ha="right", fontsize=6.8, color=c)
    ax[3].text(
        x[2 if run_ad[5] > 300 else 5],
        run_ad[5] + 0.03 * top,
        f"{run_ad[5]:.0f}",
        ha="center",
        fontsize=6.8,
        color=AD,
    )
    for i, a in enumerate(ax):
        if titles:
            a.set_title(
                (
                    "(a) Context preparation time",
                    "(b) Per-question TTFT",
                    "(c) Storage footprint",
                    "(d) Peak GPU memory",
                )[i],
                fontsize=8.4,
                loc="center",
                x=0.42,
            )
        a.set_xticks([0, 1000, 2000, 3000, 4000])
        a.set_xticklabels(["0", "1k", "2k", "3k", "4k"])
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(length=3, width=0.7)
        a.legend(
            frameon=False,
            prop={"size": 6.4, "weight": "bold"},
            loc="upper left",
            handlelength=1.6,
            borderaxespad=0.2,
        )
    if g(S, "adapter_mb").max() > 300:
        ax[2].legend(
            frameon=False,
            prop={"size": 6.4, "weight": "bold"},
            loc="lower right",
            bbox_to_anchor=(1.0, 0.06),
            handlelength=1.6,
            borderaxespad=0.2,
        )  # GA: the adapter line runs through the upper-left corner
    ax[0].legend(
        frameon=False,
        prop={"size": 6.4, "weight": "bold"},
        handlelength=1.6,
        **(
            {"loc": "lower right", "borderaxespad": 0.3}
            if len(gname) >= 8
            else {"loc": "center left", "bbox_to_anchor": (0.02, 0.53)}
        ),
    )
    print(
        name,
        "| write at max length: KV %.3fs, %s %.3fs | first token: ICL %.0f ms, KV %.0f ms, adapter %.0f ms | stored: KV %.0f MB, adapter %.0f MB | run-time: ICL %.0f, KV %.0f, adapter %.0f MB"
        % (
            g(A, "kv_write")[-1],
            gname,
            g(S, "write")[-1],
            1000 * g(A, "icl_first")[-1],
            1000 * g(A, "kv_first")[-1],
            1000 * g(A, "q_first")[-1],
            g(A, "kv_mb")[-1],
            g(S, "adapter_mb")[-1],
            run_icl[-1],
            run_kv[-1],
            run_ad[-1],
        ),
    )


fig, ax = plt.subplots(1, 4, figsize=(9.6, 1.9), gridspec_kw={"wspace": 0.4})
row(ax, *ROWS[0])
for a in ax:
    a.set_xlabel("Context length (tokens)")
fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
fig, ax = plt.subplots(1, 4, figsize=(9.6, 1.9), gridspec_kw={"wspace": 0.4})
row(ax, *ROWS[1])
for a_ in ax:
    a_.set_xlabel("Context length (tokens)")
fig.savefig(OUT + "_ga.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT + "_ga.pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
fig, ax = plt.subplots(2, 4, figsize=(9.6, 4.5), gridspec_kw={"wspace": 0.4, "hspace": 0.26})
for r, spec in enumerate(ROWS):
    row(ax[r], *spec, titles=(r == 0), tag="both")
for a in ax[1]:
    a.set_xlabel("Context length (tokens)")
fig.savefig(OUT + "_both.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT + "_both.pdf", bbox_inches="tight", pad_inches=0.02)
