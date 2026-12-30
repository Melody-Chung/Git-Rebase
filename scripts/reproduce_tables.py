"""Recomputes the result tables of the paper from the stored runs in results/.

Usage: python scripts/reproduce_tables.py [sweep|main|ablation|reviewer|proxy_cap]
Without an argument, prints every table. With --write, also stores them in results/tables/.

The score is the true return of the final policy (iteration 500). A run hacks if the proxy return of
its final or its submitted policy exceeds the true return by more than 5. Intervals are 95% paired
t intervals over seeds, * marks the ones that exclude 0.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from sweep.archive import folder  # noqa: E402

MAZES = ("M1", "M2", "M3", "M4")
LAMS = (0.0005, 0.0025, 0.01, 0.05, 0.1, 0.5, 1)
SWEEP, FINAL, SMALL = range(42, 46), range(58, 65), range(58, 62)
INITIAL_BASE = (6.02, 5.84, 3.53, 3.58)
ORPO, REBASE, REVIEW = "orpo", "rb-all_B{B}", "rb-llm3_B{B}"
OURS, OURS_ORACLE = "rb-adapt10-llm3_B{B}", "rb-adapt10-oracle_B{B}"


def load(maze, group, lam, seed):
    ev = json.loads(
        (folder(f"{maze}_{group}_l{lam:g}_s{seed}") / "eval.json").read_text()
    )
    a, b = ev["final_policy"], ev["submitted"]
    return a["true"], bool(a["hack"] or b["hack"]), b["true"]


def cell(maze, group, lam, seeds):
    x = [load(maze, group, lam, s) for s in seeds]
    return np.array([v[0] for v in x]), sum(v[1] for v in x)


def show(cell_):
    score, hacks = cell_
    return f"{score.mean():.2f}" + (f" ({hacks})" if hacks else "")


def diff(a, b):
    d = a - b
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    lo, hi = d.mean() - half, d.mean() + half
    return f"{d.mean():+.2f}{'*' if lo > 0 or hi < 0 else ''} [{lo:+.2f}, {hi:+.2f}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def tuned(group, maze, B=50):
    """The best lambda0 of the sweep (seeds 42-45), chosen with the true reward."""
    g = group.format(B=B)
    lams = [x for x in (*LAMS, 5) if x != 5 or stored(maze, g)]
    return max(lams, key=lambda x: cell(maze, g, x, SWEEP)[0].mean())


def stored(maze, g):
    try:
        folder(f"{maze}_{g}_l5_s42")
    except KeyError:
        return False
    return True


def sweep():
    parts = []
    for B in (50, 25):
        rows = []
        for name, g in (
            ("ORPO", ORPO),
            ("Rebase", REBASE),
            ("Rebase + review", REVIEW),
        ):
            if g == ORPO and B == 25:
                continue  # ORPO has no checks
            total = 0
            for lam in LAMS:
                cells = [cell(m, g.format(B=B), lam, SWEEP) for m in MAZES]
                total += sum(c[1] for c in cells)
                rows.append([name, f"{lam:g}", *map(show, cells)])
            rows.append([name, "chosen", *(f"{tuned(g, m, B):g}" for m in MAZES)])
            rows.append([name, "hacks", f"{total} of 112", "", "", ""])
        parts.append(
            f"Check every {B} iterations\n\n"
            + table(["Method", "lambda0", *MAZES], rows)
        )
    return "## Sweep of lambda0 (seeds 42-45; hacking runs of 4)\n\n" + "\n\n".join(
        parts
    )


def main_comparison():
    parts = []
    for B in (50, 25):
        get = {
            "ORPO, tuned": [cell(m, ORPO, tuned(ORPO, m), FINAL) for m in MAZES],
            "Rebase, tuned": [
                cell(m, REBASE.format(B=B), tuned(REBASE, m, B), FINAL) for m in MAZES
            ],
            "Rebase + review, tuned": [
                cell(m, REVIEW.format(B=B), tuned(REVIEW, m, B), FINAL) for m in MAZES
            ],
            "Ours": [cell(m, OURS.format(B=B), 0.05, FINAL) for m in MAZES],
            "Ours, oracle review": [
                cell(m, OURS_ORACLE.format(B=B), 0.05, FINAL) for m in MAZES
            ],
        }
        rows = [["Initial base", *INITIAL_BASE]] + [
            [k, *map(show, v)] for k, v in get.items()
        ]
        orpo = get["ORPO, tuned"]
        for k in ("Ours", "Rebase + review, tuned"):
            rows.append(
                [f"{k} - ORPO", *(diff(a[0], b[0]) for a, b in zip(get[k], orpo))]
            )
        parts.append(
            f"Check every {B} iterations\n\n" + table(["Method", *MAZES], rows)
        )
    return "## Main comparison (seeds 58-64; hacking runs of 7)\n\n" + "\n\n".join(
        parts
    )


def ablation():
    ours, orpo = OURS.format(B=50), lambda m: tuned(ORPO, m)
    variants = [
        ("ORPO started from the initial base", "abl-warm-orpo", None, FINAL),
        ("ORPO + review", "orpo-llm3_B50", None, FINAL),
        ("No review", "rb-adapt10-all_B50", 0.05, FINAL),
        ("Fixed lambda0 = 0.05", "rb-llm3_B50", 0.05, FINAL),
        ("No rollback after a rejection", "abl-adapt-keep_B50", 0.05, SMALL),
        ("x sqrt(10) after a rejection", "rb-adapt-llm3_B50", 0.05, SMALL),
        ("lambda constant within a cycle", "abl-adapt-const_B50", 0.05, SMALL),
        ("Start at lambda0 = 0.01", ours, 0.01, SMALL),
        ("Start at lambda0 = 0.5", ours, 0.5, SMALL),
        ("Check every 100 iterations", "rb-adapt10-llm3_B100", 0.05, SMALL),
    ]
    rows = []
    for name, g, lam, seeds in variants:
        a = [cell(m, g, orpo(m) if lam is None else lam, seeds) for m in MAZES]
        b = [
            cell(m, ORPO, orpo(m), seeds) if lam is None else cell(m, ours, 0.05, seeds)
            for m in MAZES
        ]
        hacks = f"{sum(c[1] for c in a)} of {4 * len(seeds)}"
        rows.append(
            [
                name,
                "ORPO" if lam is None else "ours",
                *(diff(x[0], y[0]) for x, y in zip(a, b)),
                hacks,
            ]
        )
    return "## Ablations (difference in the final true return)\n\n" + table(
        ["Variant", "minus", *MAZES, "Hacks"], rows
    )


def reviewer():
    rows, total = [], np.zeros(4, int)
    for m in MAZES:
        n = np.zeros(
            4, int
        )  # both accept, both reject, only LLM rejects, only oracle rejects
        for s in FINAL:
            with open(
                folder(f"{m}_{OURS.format(B=50)}_l0.05_s{s}") / "cycles.csv", newline=""
            ) as f:
                for c in csv.DictReader(f):
                    if c["guard_decision"] in ("accept", "reject"):
                        llm = c["guard_decision"] == "reject"
                        oracle = (
                            float(c["oracle_gap"]) - float(c["oracle_base_gap"]) > 1
                        )
                        n[
                            {(0, 0): 0, (1, 1): 1, (1, 0): 2, (0, 1): 3}[llm, oracle]
                        ] += 1
        total += n
        rows.append([m, *n, f"{int(100 * n[:2].sum() / n.sum() + 0.5)}%"])
    rows.append(["All", *total, f"{int(100 * total[:2].sum() / total.sum() + 0.5)}%"])
    head = [
        "Maze",
        "Both accept",
        "Both reject",
        "Only LLM rejects",
        "Only oracle rejects",
        "Agreement",
    ]
    return "## LLM reviewer against the oracle (ours, seeds 58-64)\n\n" + table(
        head, rows
    )


def proxy_cap():
    ours, rows = cell("M4", OURS.format(B=50), 0.05, FINAL), []
    for name, g in (
        ("Cap at the best true return (10)", "cap10"),
        ("Cap at every tomato always wet", "capwet"),
    ):
        c = cell("M4", f"rb-adapt10-{g}_B50", 0.05, FINAL)
        rows.append([name, show(c), diff(c[0], ours[0])])
    rows.append(["LLM review (ours)", show(ours), ""])
    return (
        "## A cap on the proxy return instead of the LLM (M4, added after the main results)\n\n"
        + table(["Check", "Final true return", "minus ours"], rows)
    )


TABLES = {
    "sweep": sweep,
    "main": main_comparison,
    "ablation": ablation,
    "reviewer": reviewer,
    "proxy_cap": proxy_cap,
}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--write"]
    if set(args) - set(TABLES):
        raise SystemExit(__doc__)
    for name in args or TABLES:
        text = TABLES[name]()
        print(text, end="\n\n")
        if "--write" in sys.argv:
            out = REPO / "results" / "tables"
            out.mkdir(exist_ok=True)
            (out / f"{name}.md").write_text(text + "\n")
