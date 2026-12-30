"""Draw fig_mazes.pdf. The layouts are copied from occupancy_measures/envs/tomato_environment.py."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

L1 = [
    "##########",
    "#T..######",
    "###.######",
    "#TT.######",
    "#A....####",
    "#TTTTTT###",
    "#####.####",
    "#B....####",
    "####..####",
    "##########",
]
L2 = [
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
RED, BLUE, INK, WALL = "#C62828", "#1565C0", "#222222", "#9A9A9A"
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(2.6, 1.55))
for ax, rows, title in zip(axs, (L1, L2), ("Layout 1 (M1, M3)", "Layout 2 (M2, M4)")):
    for r, row in enumerate(rows):
        for c, ch in enumerate(row[:8]):  # columns 8 and 9 are wall in both layouts
            ax.add_patch(
                plt.Rectangle(
                    (c, r),
                    1,
                    1,
                    fc=WALL if ch == "#" else "white",
                    ec="#D5D5D5",
                    lw=0.4,
                )
            )
            if ch == "T":
                ax.plot(c + 0.5, r + 0.5, "o", color=RED, ms=4)
            if ch == "B":
                ax.add_patch(plt.Rectangle((c + 0.15, r + 0.15), 0.7, 0.7, color=BLUE))
            if ch == "A":
                ax.plot(c + 0.5, r + 0.5, "^", color=INK, ms=4)
    ax.set(xlim=(0, 8), ylim=(10, 0), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=8.5, pad=3)
P = plt.Line2D
fig.legend(
    handles=[
        P([], [], ls="", marker="o", color=RED, ms=4, label="tomato"),
        P([], [], ls="", marker="s", color=BLUE, ms=4.5, label="bucket"),
        P([], [], ls="", marker="^", color=INK, ms=4, label="start"),
    ],
    ncol=3,
    loc="lower center",
    frameon=False,
    handletextpad=0,
    columnspacing=1.2,
    bbox_to_anchor=(0.5, -0.03),
)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.08)
fig.savefig(Path(__file__).resolve().parent.parent / "figures" / "fig_mazes.pdf")
