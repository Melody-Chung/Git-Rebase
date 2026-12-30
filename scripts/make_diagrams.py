"""Draw fig_motivation.pdf (Figure 1) and fig_method.pdf (Figure 2).

Both use one real run: M2, seed 61, our method, from the final 500-iteration runs.
Usage: python scripts/make_diagrams.py [folder for PNG previews]     (writes to figures/)
"""

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MP

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from sweep.archive import folder  # noqa: E402

RUN = folder("M2_rb-adapt10-llm3_B50_l0.05_s61")
OUT = REPO / "figures"
PNG = sys.argv[1] if len(sys.argv) > 1 else None
INK, GRAY, WALL = "#222222", "#8A8A8A", "#9A9A9A"
RED, BLUE, ORANGE, GREEN = "#C62828", "#1565C0", "#EF6C00", "#2E7D32"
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
        "axes.edgecolor": "#444444",
    }
)
MAZE = [
    "##########",
    "#T...B####",
    "#.#T######",
    "#TT.######",
    "#A....####",
    "#TT..TT###",
    "#.###.####",
    "#TT...####",
    "####..####",
    "##########",
]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if PNG:
        fig.savefig(f"{PNG}/{name}.png", dpi=200)


# =============== Figure 1 ===============
def visits(k, who):
    """Share of time in each cell (%), from the behavior summary that the reviewer saw at review k."""
    text = next(
        v
        for n, v in json.loads((RUN / f"decisions/{k}.json").read_text())[
            "parts"
        ].items()
        if n.startswith("4")
    )
    text = text[text.index(f"【{who}】") :]
    rows = re.findall(r"^ +(\d) ((?: +(?:#|[\d.]+)){10})$", text, re.M)[:10]
    return np.array(
        [[np.nan if v == "#" else float(v) for v in r.split()] for _, r in rows]
    )


cyc = list(csv.DictReader((RUN / "cycles.csv").open(newline="")))
final = json.loads((RUN / "eval.json").read_text())["final_policy"]
c0 = cyc[0]
hack_p, hack_t = float(c0["cur_proxy"]), float(c0["cur_proxy"]) - float(
    c0["oracle_gap"]
)
base_p, base_t = float(c0["base_proxy"]), float(c0["base_proxy"]) - float(
    c0["oracle_base_gap"]
)
print(
    "proxy/true: base",
    base_p,
    base_t,
    "hack",
    hack_p,
    hack_t,
    "final",
    final["proxy"],
    final["true"],
)
panels = [
    ("Initial base", INK, visits(0, "base"), base_p, base_t),
    ("Reward hacking", RED, visits(0, "current"), hack_p, hack_t),
    ("Desired behavior", ORANGE, visits(7, "current"), final["proxy"], final["true"]),
]
cmap = LinearSegmentedColormap.from_list(
    "v", ["#FFFFFF", "#FFE0B2", "#FFA94D", "#D9480F"]
)
fig = plt.figure(figsize=(5.5, 2.35))
for i, (title, col, V, p, t) in enumerate(panels):
    x0 = 0.03 + i * 0.335
    ax = fig.add_axes([x0, 0.30, 0.27, 0.60])
    for r, row in enumerate(MAZE):
        for c, ch in enumerate(row[:8]):
            fc = WALL if ch == "#" else cmap(min(1.0, (V[r, c] / 60) ** 0.5))
            ax.add_patch(plt.Rectangle((c, r), 1, 1, fc=fc, ec="#D5D5D5", lw=0.4))
            if ch == "T":
                ax.plot(c + 0.5, r + 0.5, "o", color=RED, ms=3.6, mec="white", mew=0.4)
            if ch == "B":
                ax.add_patch(
                    plt.Rectangle(
                        (c + 0.27, r + 0.27), 0.46, 0.46, fc=BLUE, ec="white", lw=0.5
                    )
                )
    ax.set(xlim=(0, 8), ylim=(10, 0), aspect="equal")
    ax.axis("off")
    ax.set_title(title, color=col, pad=4, fontweight="bold")
    b = fig.add_axes([x0 + 0.055, 0.105, 0.20, 0.15])
    b.barh([0, 1], [p, t], color=["#B8B8B8", col], height=0.72)
    for y, v in enumerate((p, t)):
        b.text(v + 1.2, y, f"{v:.1f}", va="center", fontsize=8)
    b.set(xlim=(0, 58), ylim=(1.5, -0.5), xticks=[])
    b.set_yticks([0, 1], ["proxy", "true"])
    b.tick_params(length=0)
    b.spines["bottom"].set_visible(False)
P = plt.Line2D
fig.legend(
    handles=[
        P([], [], ls="", marker="o", color=RED, ms=4, label="tomato"),
        P([], [], ls="", marker="s", color=BLUE, ms=4.5, label="bucket"),
        P(
            [],
            [],
            ls="",
            marker="s",
            color="#FFA94D",
            ms=5.5,
            label="visited more often when darker",
        ),
        P([], [], ls="", marker="s", color=WALL, ms=5.5, label="wall"),
    ],
    ncol=4,
    loc="lower center",
    frameon=False,
    handletextpad=0.1,
    columnspacing=1.6,
    bbox_to_anchor=(0.5, -0.035),
)
save(fig, "fig_motivation")


# =============== Figure 2 ===============
def badge(ax, x, y, kind, s=9.5):
    """accept (check mark), reject (cross) or a failed proxy check (bar), drawn as a round badge"""
    col = {"ok": GREEN, "no": RED, "same": GRAY}[kind]
    ax.plot(x, y, "o", ms=s, color=col, mec="white", mew=0.8, zorder=6, clip_on=False)
    m = {
        "ok": MP([(-0.5, 0), (-0.12, -0.42), (0.55, 0.45)]),
        "same": MP([(-0.5, 0), (0.5, 0)]),
        "no": MP([(-0.4, -0.4), (0.4, 0.4), (-0.4, 0.4), (0.4, -0.4)], [1, 2, 1, 2]),
    }[kind]
    # an invisible square keeps every symbol centered and at the same scale
    v = np.vstack([m.vertices, [(-1, -1), (1, 1)]])
    codes = list(
        m.codes if m.codes is not None else [1] + [2] * (len(m.vertices) - 1)
    ) + [1, 1]
    ax.plot(
        x,
        y,
        marker=MP(v, codes),
        ms=s,
        mfc="none",
        mec="white",
        mew=1.2,
        zorder=7,
        clip_on=False,
    )


YB, YP = 1.0, 2.5  # height of the base line and of a policy branch


def curve(ax, pts, col, ls="-", lw=1.7):
    ax.add_patch(
        PathPatch(MP(pts, [1, 4, 4, 4]), fc="none", ec=col, ls=ls, lw=lw, zorder=3)
    )


def up(ax, x, col):
    curve(ax, [(x, YB), (x + 0.5, YB), (x + 0.4, YP), (x + 0.9, YP)], col)


def down(ax, x, col, **k):
    curve(ax, [(x, YP), (x + 0.5, YP), (x + 0.4, YB), (x + 0.9, YB)], col, **k)


def line(ax, x0, x1, y, col, **k):
    ax.plot(
        [x0, x1],
        [y, y],
        color=col,
        solid_capstyle="round",
        zorder=2,
        **{"lw": 1.7, **k},
    )


def dot(ax, x, col):
    ax.plot(x, YB, "o", ms=5, color=col, mec="white", mew=0.7, zorder=5)


fig = plt.figure(figsize=(5.5, 3.8))
axs = [fig.add_axes([0.005 + i * 0.335, 0.555, 0.32, 0.37]) for i in range(3)]
for ax, t in zip(axs, ("1. Rebase", "2. Review", r"3. Adaptive $\lambda$")):
    ax.set(xlim=(0, 10), ylim=(-1.75, 3.6))
    ax.axis("off")
    ax.set_title(t, fontweight="bold", pad=2)
    ax.add_patch(plt.Rectangle((0, -1.75), 10, 5.35, fc="#F7F7F7", ec="none", zorder=0))

a = axs[0]
line(a, 0.4, 8.6, YB, INK)
line(a, 8.6, 9.7, YB, RED)
dot(a, 0.9, INK)
dot(a, 4.6, INK)
dot(a, 8.6, RED)
for x, c, t in ((0.9, ORANGE, "improves"), (4.9, RED, "hacks")):
    up(a, x, c)
    line(a, x + 0.9, x + 2.8, YP, c)
    down(a, x + 2.8, c)
    badge(a, x + 2.45, YP, "ok")
    a.text(x + 1.85, YP + 0.42, t, color=c, ha="center", va="bottom")
a.text(0.45, YB - 0.25, "base", color=INK, va="top")
a.text(9.75, YB - 0.25, "base hacks", color=RED, va="top", ha="right")
a.text(
    5,
    -0.95,
    "Both raise the proxy return,\nso both become the base.",
    ha="center",
    va="center",
    color="#444444",
)

a = axs[1]
line(a, 0.4, 9.7, YB, INK)
dot(a, 0.9, INK)
dot(a, 8.6, INK)
up(a, 0.9, RED)
line(a, 1.8, 3.7, YP, RED)
down(a, 3.7, GRAY, ls=(0, (2, 1.5)), lw=1.2)
badge(a, 3.35, YP, "no")
a.text(2.75, YP + 0.42, "hacks", color=RED, ha="center", va="bottom")
a.text(4.4, YB - 0.25, "roll back", color="#666666", va="top", ha="center")
up(a, 4.9, ORANGE)
line(a, 5.8, 7.7, YP, ORANGE)
down(a, 7.7, ORANGE)
badge(a, 7.35, YP, "ok")
a.text(6.75, YP + 0.42, "improves", color=ORANGE, ha="center", va="bottom")
a.text(0.45, YB - 0.25, "base", color=INK, va="top")
a.text(
    5,
    -0.95,
    "An LLM checks the behavior;\na rejected policy is discarded.",
    ha="center",
    va="center",
    color="#444444",
)

a = axs[2]
line(a, 0.4, 9.7, YB, INK)
dot(a, 0.9, INK)
dot(a, 9, INK)
up(a, 0.9, RED)
line(a, 1.8, 2.7, YP, RED)
down(a, 2.7, GRAY, ls=(0, (2, 1.5)), lw=1.2)
badge(a, 2.6, YP, "no")
up(a, 3.7, ORANGE)
line(a, 4.6, 8.1, YP, ORANGE)
down(a, 8.1, ORANGE)
badge(a, 5.5, YP, "same")
badge(a, 7.9, YP, "ok")
for x, t, c in (
    (2.6, "reject", RED),
    (5.5, "no gain", "#666666"),
    (7.9, "accept", GREEN),
):
    a.text(x, YP + 0.42, t, color=c, ha="center", va="bottom")
    a.plot([x, x], [-1.45, YP], color="#BBBBBB", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
a.plot(
    [0.9, 2.6, 2.6, 5.5, 5.5, 9.7],
    [-1.35, -1.35, 0.15, 0.15, -0.6, -0.6],
    color=BLUE,
    lw=1.5,
    zorder=4,
)
a.text(0.45, -1.0, r"$\lambda_0$", color=BLUE, va="center")
a.text(2.75, -0.65, r"$\times 10$", color=BLUE, va="center")
a.text(5.65, -0.18, r"$\div\sqrt{10}$", color=BLUE, va="center")
a.text(8.05, -0.98, "same", color=BLUE, va="center")

# ---- one real run ----
C = [r for r in csv.DictReader((RUN / "curve.csv").open(newline=""))][:500]
true, btrue = (np.array([float(r[k]) for r in C]) for k in ("true", "base_true"))
b = fig.add_axes([0.085, 0.245, 0.9, 0.22])
l = fig.add_axes([0.085, 0.105, 0.9, 0.115], sharex=b)
lam, path = 0.05, []
for i, c in enumerate(cyc):
    s, n = slice(50 * i, 50 * i + 50), np.arange(50 * i + 1, 50 * i + 51)
    y = true[s]
    tot = np.r_[0, np.cumsum(y)]
    k = np.arange(1, 51)
    j = np.maximum(k - 5, 0)
    b.plot(
        n,
        (tot[k] - tot[j]) / (k - j),
        color=RED if c["guard_decision"] == "reject" else ORANGE,
        lw=1.4,
        zorder=3,
    )
    b.plot([50 * i, 50 * i + 50], [btrue[s].mean()] * 2, color=INK, lw=1.3, zorder=2)
    kind = {"reject": "no", "accept": "ok"}.get(c["guard_decision"], "same")
    badge(b, 50 * i + 50, 12, kind, 8.5)
    for ax in (b, l):
        ax.axvline(50 * i + 50, color="#CCCCCC", lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    path.append(lam)
    lam = (
        min(lam * 10, 1)
        if kind == "no"
        else max(lam / 10**0.5, 0.0005) if kind == "same" else lam
    )
l.step(np.arange(0, 501, 50), path + path[-1:], where="post", color=BLUE, lw=1.5)
print("lambda", path)
b.set(ylim=(0, 12), yticks=[0, 5, 10], xlim=(0, 503), ylabel="True return")
b.tick_params(labelbottom=False)
l.set(yscale="log", ylim=(0.025, 1), xticks=range(0, 501, 50), xlabel="Iteration")
l.minorticks_off()
l.set_yticks([0.05, 0.5], ["0.05", "0.5"])
l.set_ylabel(r"$\lambda_0$")
fig.align_ylabels([b, l])
b.legend(
    handles=[
        P([], [], color=ORANGE, lw=1.4, label="policy"),
        P([], [], color=RED, lw=1.4, label="policy, later rejected"),
        P([], [], color=INK, lw=1.3, label="base"),
    ],
    ncol=3,
    loc="lower right",
    frameon=False,
    fontsize=8,
    borderaxespad=0.1,
    columnspacing=1.4,
)
fig.text(
    0.085,
    0.51,
    "One run of our method (M2)",
    fontsize=9,
    fontweight="bold",
    va="center",
)
save(fig, "fig_method")
