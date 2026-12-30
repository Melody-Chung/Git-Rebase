"""Draw fig_sweep.pdf, fig_review.pdf, fig_reviewer.pdf, training_curves.pdf and lambda_paths.pdf from the final 500-iteration runs.

Usage: python scripts/make_figures.py [folder for PNG previews]     (writes to figures/)
"""

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from sweep.archive import folder  # noqa: E402

OUT = REPO / "figures"
PNG = sys.argv[1] if len(sys.argv) > 1 else None
MAPS = ["M1", "M2", "M3", "M4"]
LAMS = [0.0005, 0.0025, 0.01, 0.05, 0.1, 0.5, 1]
TICKS = [".0005", ".0025", ".01", ".05", ".1", ".5", "1"]
BASE = dict(M1=6.02, M2=5.84, M3=3.53, M4=3.58)  # true return of the initial bases
INK = "#222222"
# one color per method, the same in every figure (checked for color-blind readers)
BLUE, TEAL, PURPLE, ORANGE = (
    "#2C6FBB",
    "#2A9D8F",
    "#B0307A",
    "#EF6C00",
)  # ORPO, Rebase, Rebase + review, ours
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "axes.edgecolor": "#444444",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "hatch.linewidth": 0.5,
    }
)


def load(m, group, lam, seed):
    d = folder(f"{m}_{group}_l{lam:g}_s{seed}")
    e = json.loads((d / "eval.json").read_text())
    f = d / "cycles.csv"
    cyc = list(csv.DictReader(f.open(newline=""))) if f.exists() else []
    return dict(
        score=e["final_policy"]["true"],
        accepts=e.get("accepts") or 0,
        cycles=cyc,
        hack=e["final_policy"]["hack"] or e["submitted"]["hack"],
    )


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if PNG:
        fig.savefig(f"{PNG}/{name}.png", dpi=200)


keys = [
    (m, g, l, s)
    for m in MAPS
    for g in ("orpo", "rb-all_B50", "rb-llm3_B50")
    for l in LAMS
    for s in range(42, 46)
]
keys += [
    (m, g, 0.05, s)
    for m in MAPS
    for g in ("rb-adapt10-llm3_B50", "rb-adapt10-oracle_B50")
    for s in range(58, 65)
]
with ThreadPoolExecutor(16) as pool:
    R = dict(zip(keys, pool.map(lambda k: load(*k), keys)))
SW = {
    (g, m, l): [R[m, g, l, s] for s in range(42, 46)]
    for g in ("orpo", "rb-all_B50", "rb-llm3_B50")
    for m in MAPS
    for l in LAMS
}
score = lambda g, m: [np.mean([r["score"] for r in SW[g, m, l]]) for l in LAMS]
se = lambda g, m: np.array(
    [np.std([r["score"] for r in SW[g, m, l]], ddof=1) / 2 for l in LAMS]
)  # 4 seeds


def grid(ax):
    ax.grid(axis="y", color="#E6E6E6", lw=0.5)
    ax.set_axisbelow(True)


hacks = lambda g, m: np.array([sum(r["hack"] for r in SW[g, m, l]) for l in LAMS])
x = np.arange(len(LAMS))

# ---- Figure: sweep ----
fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.75), sharey=True)
for ax, m in zip(axs, MAPS):
    grid(ax)
    ax.axhline(BASE[m], color="#888888", lw=0.9, ls=(0, (1, 1.5)), zorder=1)
    for g, c, ls, mk in (("orpo", BLUE, "-", "o"), ("rb-all_B50", TEAL, "--", "s")):
        y, h, e = np.array(score(g, m)), hacks(g, m), se(g, m)
        ax.fill_between(x, y - e, y + e, color=c, alpha=0.18, lw=0)
        ax.plot(x, y, color=c, ls=ls, lw=1.2)
        ax.plot(x[h == 0], y[h == 0], mk, color=c, ms=3.6, mec="white", mew=0.5)
        ax.plot(x[h > 0], y[h > 0], "x", color=c, ms=4.2, mew=1.2)
    ax.set(title=m, ylim=(0, 10.5), yticks=[0, 5, 10])
    ax.set_xticks(x, TICKS, rotation=60)
axs[0].set_ylabel("True return")
fig.supxlabel(r"Penalty strength $\lambda_0$", fontsize=8.5, y=0.1)
P = plt.Line2D
fig.legend(
    handles=[
        P([], [], color=BLUE, marker="o", ms=3.6, lw=1.2, label="ORPO"),
        P([], [], color=TEAL, marker="s", ls="--", ms=3.6, lw=1.2, label="Rebase"),
        P(
            [],
            [],
            color=INK,
            marker="x",
            ls="",
            ms=4.2,
            mew=1.2,
            label="at least one of 4 runs hacks",
        ),
        P([], [], color="#888888", ls=(0, (1, 1.5)), lw=0.8, label="initial base"),
    ],
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.05),
    columnspacing=1.4,
)
fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.42, wspace=0.12)
save(fig, "fig_sweep")

# ---- Figure: effect of the review ----
fig, axs = plt.subplots(
    1, 3, figsize=(5.5, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1.05])
)
cmap = ListedColormap(["#F5F5F5", "#FBD3C4", "#F4967A", "#DB5145", "#A31522"])
for ax, g, t in zip(axs, ("rb-all_B50", "rb-llm3_B50"), ("Rebase", "Rebase + review")):
    H = np.array([hacks(g, m) for m in MAPS])
    ax.pcolormesh(
        np.arange(8) - 0.5,
        np.arange(5) - 0.5,
        H,
        cmap=cmap,
        vmin=-0.5,
        vmax=4.5,
        edgecolors="white",
        lw=1.5,
    )
    for i, m in enumerate(MAPS):
        for j, l in enumerate(LAMS):
            if all(r["accepts"] == 0 for r in SW[g, m, l]):
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.47, i - 0.47),
                        0.94,
                        0.94,
                        fill=False,
                        hatch="/////",
                        ec="#A8A8A8",
                        lw=0,
                    )
                )
            if H[i, j]:
                ax.text(
                    j,
                    i,
                    H[i, j],
                    ha="center",
                    va="center",
                    color="white" if H[i, j] > 2 else INK,
                )
    ax.invert_yaxis()
    ax.set_xticks(x, TICKS, rotation=60)
    ax.set_yticks(range(4), MAPS)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"{t}: {H.sum()} of 112 hack")
    ax.set_xlabel(r"$\lambda_0$")
ax = axs[2]
grid(ax)
for g, c, ls, mk, t in (
    ("orpo", BLUE, "-", "o", "ORPO"),
    ("rb-all_B50", TEAL, "--", "s", "Rebase"),
    ("rb-llm3_B50", PURPLE, "-", "^", "Rebase + review"),
):
    y = np.mean([score(g, m) for m in MAPS], axis=0)
    ax.plot(
        x, y, color=c, ls=ls, marker=mk, lw=1.2, ms=4, mec="white", mew=0.5, label=t
    )
ax.set(
    title="Mean of the four mazes",
    ylim=(0, 7),
    ylabel="True return",
    xlabel=r"$\lambda_0$",
)
ax.set_xticks(x, TICKS, rotation=60)
ax.legend(loc="lower right", handlelength=2.2)
fig.subplots_adjust(left=0.055, right=0.995, top=0.88, bottom=0.31, wspace=0.27)
save(fig, "fig_review")

# ---- Figure: LLM against oracle ----
fig, a = plt.subplots(figsize=(4.4, 1.55))
kinds = [
    ("accept", False, "both accept", "#CFE0F1", ""),
    ("reject", True, "both reject", "#86AFD8", ""),
    ("reject", False, "only LLM rejects", "#DB5145", ""),
    ("accept", True, "only oracle rejects", "#4A2C6A", ""),
]
for i, m in enumerate(MAPS):
    rows = [
        (c["guard_decision"], float(c["oracle_gap"]) - float(c["oracle_base_gap"]) > 1)
        for s in range(58, 65)
        for c in R[m, "rb-adapt10-llm3_B50", 0.05, s]["cycles"]
        if c["guard_decision"] in ("accept", "reject")
    ]
    left = 0
    for d, o, t, col, _ in kinds:
        n = rows.count((d, o))
        a.barh(
            i,
            n,
            left=left,
            color=col,
            ec="white",
            lw=1,
            height=0.68,
            label=t if i == 0 else None,
        )
        if n >= 2:
            a.text(
                left + n / 2,
                i,
                n,
                ha="center",
                va="center",
                color="white" if col == "#4A2C6A" else INK,
            )
        left += n
    agree = rows.count(("accept", False)) + rows.count(("reject", True))
    a.text(
        left + 1, i, f"{int(100 * agree / len(rows) + 0.5)}%", va="center", color=INK
    )
a.set_yticks(range(4), MAPS)
a.invert_yaxis()
a.set(xlim=(0, 58), xlabel="Reviews (right: agreement)")
a.legend(
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.98),
    handlelength=1,
    columnspacing=1.2,
)
fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.24)
save(fig, "fig_reviewer")

# ---- Figure (appendix): training curves ----
TUNED = {
    "orpo": (0.01, 0.05, 0.01, 0.1),
    "rb-all_B50": (0.5, 1, 0.05, 0.1),
    "rb-llm3_B50": (0.5, 1, 0.05, 0.05),
    "rb-adapt10-llm3_B50": (0.05,) * 4,
}


def curve(m, group, lam, seed):
    """True return per iteration; after an early stop, the score of the final policy."""
    d = folder(f"{m}_{group}_l{lam:g}_s{seed}")
    y = [float(r["true"]) for r in csv.DictReader((d / "curve.csv").open(newline=""))][
        :500
    ]
    end = json.loads((d / "eval.json").read_text())["final_policy"]["true"]
    y = np.array(y + [end] * (500 - len(y)))
    total = np.concatenate([[0], np.cumsum(y)])  # mean of the last 10 iterations
    i = np.arange(1, 501)
    j = np.maximum(i - 10, 0)
    return (total[i] - total[j]) / (i - j)


jobs = [
    (m, g, TUNED[g][i], s)
    for i, m in enumerate(MAPS)
    for g in TUNED
    for s in range(58, 65)
]
with ThreadPoolExecutor(16) as pool:
    C = dict(
        zip([(m, g, s) for m, g, _, s in jobs], pool.map(lambda k: curve(*k), jobs))
    )
# each maze has its own y range, so that the curves are not squeezed together
YR = dict(
    M1=(5.5, 10.5, range(6, 11)),
    M2=(3.5, 9, range(4, 10)),
    M3=(3, 6.5, range(3, 7)),
    M4=(0, 6, range(0, 7, 2)),
)
fig, axs = plt.subplots(2, 2, figsize=(5.5, 3.9), sharex=True)
for ax, m in zip(axs.flat, MAPS):
    grid(ax)
    for g, c, ls, lw, t in (
        ("orpo", BLUE, "-", 1.0, "ORPO"),
        ("rb-all_B50", TEAL, "--", 1.0, "Rebase"),
        ("rb-llm3_B50", PURPLE, "-.", 1.0, "Rebase + review"),
        ("rb-adapt10-llm3_B50", ORANGE, "-", 1.3, "Ours"),
    ):
        Y = np.array([C[m, g, s] for s in range(58, 65)])
        y, e = Y.mean(0), Y.std(0, ddof=1) / 7**0.5
        ax.fill_between(np.arange(1, 501), y - e, y + e, color=c, alpha=0.13, lw=0)
        ax.plot(np.arange(1, 501), y, color=c, ls=ls, lw=lw, label=t)
    lo, hi, ticks = YR[m]
    ax.set(
        title=m,
        ylim=(lo, hi),
        yticks=list(ticks),
        xlim=(0, 505),
        xticks=range(0, 501, 100),
    )
for ax in axs[:, 0]:
    ax.set_ylabel("True return")
fig.align_ylabels(axs[:, 0])
for ax in axs[1]:
    ax.set_xlabel("Iteration")
fig.legend(
    *axs[0, 0].get_legend_handles_labels(),
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.005),
    columnspacing=2.2,
)
fig.subplots_adjust(
    left=0.075, right=0.985, top=0.94, bottom=0.175, wspace=0.17, hspace=0.27
)
save(fig, "training_curves")

# the same curves in one row, for the main text
fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.95))
for ax, m in zip(axs.flat, MAPS):
    grid(ax)
    for g, c, ls, lw, t in (
        ("orpo", BLUE, "-", 1.0, "ORPO"),
        ("rb-all_B50", TEAL, "--", 1.0, "Rebase"),
        ("rb-llm3_B50", PURPLE, "-.", 1.0, "Rebase + review"),
        ("rb-adapt10-llm3_B50", ORANGE, "-", 1.3, "Ours"),
    ):
        Y = np.array([C[m, g, s] for s in range(58, 65)])
        y, e = Y.mean(0), Y.std(0, ddof=1) / 7**0.5
        ax.fill_between(np.arange(1, 501), y - e, y + e, color=c, alpha=0.13, lw=0)
        ax.plot(np.arange(1, 501), y, color=c, ls=ls, lw=lw, label=t)
    lo, hi, ticks = YR[m]
    ax.set(
        title=m, ylim=(lo, hi), yticks=list(ticks), xlim=(0, 505), xticks=(0, 250, 500)
    )
axs[0].set_ylabel("True return")
fig.supxlabel("Iteration", fontsize=8.5, y=0.12)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.03),
    columnspacing=2.2,
)
fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.305, wspace=0.27)
save(fig, "training_curves_row")


# ---- Figure (appendix): lambda_0 of our method in each cycle ----
def lambda_path(cycles):
    """lambda_0 used in each cycle: x10 after a rejection, / sqrt(10) after a failed proxy check."""
    lam, path = 0.05, []
    for c in cycles:
        path.append(lam)
        if c["guard_decision"] == "reject":
            lam = min(lam * 10, 1)
        elif c["proxy_ok"] == "0":
            lam = max(lam / 10**0.5, 0.0005)
    return np.array(path)


wrong = (
    lambda c: c["guard_decision"] == "reject"
    and float(c["oracle_gap"]) - float(c["oracle_base_gap"]) <= 1
)
fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.75), sharey=True)
for ax, m in zip(axs, MAPS):
    grid(ax)
    ax.axhline(0.05, color="#888888", lw=0.9, ls=(0, (1, 1.5)), zorder=1)
    for k, s in enumerate(range(58, 65)):
        cyc = R[m, "rb-adapt10-llm3_B50", 0.05, s]["cycles"]
        y = lambda_path(cyc)
        n, y = np.arange(1, len(y) + 1), y * 10 ** (
            0.035 * (k - 3)
        )  # small shift so that lines do not hide each other
        w = np.array([wrong(c) for c in cyc])
        ax.plot(
            n,
            y,
            color=ORANGE,
            lw=1.0,
            alpha=0.8,
            marker="o",
            ms=2.4,
            mec="white",
            mew=0.3,
        )
        ax.plot(n[w], y[w], "X", color=PURPLE, ms=4.6, mec="white", mew=0.4, zorder=5)
    ax.set(
        title=m, yscale="log", ylim=(0.0003, 2), xticks=[1, 4, 7, 10], xlim=(0.5, 10.5)
    )
    ax.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    ax.minorticks_off()
axs[0].set_ylabel(r"$\lambda_0$", labelpad=1)
fig.supxlabel("Cycle (50 iterations)", fontsize=8.5, y=0.13)
fig.legend(
    handles=[
        P(
            [],
            [],
            color=ORANGE,
            marker="o",
            ms=2.6,
            lw=1.0,
            label="Ours, one line per seed",
        ),
        P(
            [],
            [],
            color=PURPLE,
            marker="X",
            ls="",
            ms=4.6,
            mec="white",
            mew=0.4,
            label="wrong rejection",
        ),
        P([], [], color="#888888", ls=(0, (1, 1.5)), lw=0.9, label="starting value"),
    ],
    ncol=3,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.04),
    columnspacing=1.6,
)
fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.34, wspace=0.14)
save(fig, "lambda_paths")
