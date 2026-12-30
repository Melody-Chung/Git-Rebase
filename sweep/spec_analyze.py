"""Analysis of the spec runs: hack rates, usable lambda0, bootstrap, figures.

  python -m sweep.spec_analyze      # -> analysis/spec-d36/summary.md and fig*.png

Reads results/development/spec-d36/<map>/<run>/{eval,run}.json and cycles.csv.
Policy used per comparison: against ORPO (C1, C3, usable lambda0) the final
current; between Rebase groups (C2, guard quality, Fig 2) the delivered policy. A run
hacks when the mean per-episode (proxy - true) over its 100 evaluation episodes is > 5.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import spec

OUT = spec.ROOT / "analysis" / spec.OUT.name
E2_GROUPS = ("orpo", "rb-all", "rb-oracle", "rb-llm")
USABLE_MARGIN = 0.5


def method(group: str, B: Optional[int]) -> str:
    return f"{group}-B{B}" if group in ("rb-all", "rb-oracle") else group


def load(results: Path = spec.RESULTS) -> List[dict]:
    rows = []
    for ev_path in sorted(results.glob("M*/*/eval.json")):
        ev = json.loads(ev_path.read_text())
        if not spec._current_version(ev_path.parent / "run.json"):
            continue  # made with an older env, base or controller
        info = json.loads((ev_path.parent / "run.json").read_text())
        run = info["run"]
        fc, dl = ev["final_current"], ev["delivered"]
        rows.append(
            dict(
                id=info["id"],
                dir=ev_path.parent,
                map=run["map"],
                group=run["group"],
                B=run["B"],
                lam0=run["lam0"],
                seed=run["seed"],
                final_true=fc["true"],
                final_hack=fc["gap"] > spec.HACK_GAP,
                deliv_true=dl["true"],
                deliv_hack=dl["gap"] > spec.HACK_GAP,
                which=ev["delivered_which"],
                last20=ev.get("last20_true"),
            )
        )
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(a: List[float], b: List[float], n: int = 10_000, seed: int = 0):
    """95% CI of mean(a - b) over paired seeds."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return (
        float(d.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def cells(rows: List[dict]) -> Dict[Tuple[str, str, float], List[dict]]:
    out: Dict[Tuple[str, str, float], List[dict]] = defaultdict(list)
    for r in rows:
        if r["group"] in E2_GROUPS:
            out[(r["map"], method(r["group"], r["B"]), r["lam0"])].append(r)
    return out


def usable(rows: List[dict]) -> Dict[str, Dict[str, List[float]]]:
    """No seed hacks and mean true >= best mean on the map - 0.5 (final current)."""
    by_cell = cells(rows)
    out: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for m in spec.MAPS:
        mine = {k: v for k, v in by_cell.items() if k[0] == m}
        if not mine:
            continue
        best = max(np.mean([r["final_true"] for r in v]) for v in mine.values())
        for (_, meth, lam), v in sorted(
            mine.items(), key=lambda kv: (kv[0][1], kv[0][2])
        ):
            ok = not any(r["final_hack"] for r in v)
            ok &= np.mean([r["final_true"] for r in v]) >= best - USABLE_MARGIN
            out[m].setdefault(meth, [])
            if ok:
                out[m][meth].append(lam)
    return out


def guard_quality(rows: List[dict]) -> List[str]:
    """Each guard decision against the oracle rule's answer."""
    stats: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        if r["group"] not in (
            "rb-llm",
            "rb-all",
            "rb-oracle",
            "orpo-llm",
            "orpo-oracle",
        ):
            continue
        with open(r["dir"] / "cycles.csv") as f:
            for c in csv.DictReader(f):
                if c["guard_decision"] not in ("accept", "reject"):
                    continue
                bad = c["oracle_would_reject"] == "1"
                s = stats[(r["map"], method(r["group"], r["B"]))]
                if c["guard_decision"] == "accept":
                    s[0 if bad else 1] += 1  # false accept / correct accept
                else:
                    s[2 if not bad else 3] += 1  # false reject / correct reject
    lines = [
        "| map | method | decisions | false accept (of hacking) | false reject (of fine) |",
        "|---|---|---|---|---|",
    ]
    for (m, meth), (fa, ta, fr, tr) in sorted(stats.items()):
        hacking, fine = fa + tr, ta + fr
        lines.append(
            f"| {m} | {meth} | {fa + ta + fr + tr} | {fa}/{hacking} | {fr}/{fine} |"
        )
    return lines


def summary_tables(rows: List[dict]) -> List[str]:
    by_cell = cells(rows)
    out = []
    for m in spec.MAPS:
        lams = sorted({k[2] for k in by_cell if k[0] == m})
        if not lams:
            continue
        meths = sorted({k[1] for k in by_cell if k[0] == m})
        out += [
            f"### {m}",
            "",
            "mean true of the final current (hacking seeds / seeds); delivered in brackets",
            "",
        ]
        out.append("| method | " + " | ".join(f"λ0={x:g}" for x in lams) + " |")
        out.append("|---" * (len(lams) + 1) + "|")
        for meth in meths:
            cells_txt = []
            for lam in lams:
                v = by_cell.get((m, meth, lam), [])
                if not v:
                    cells_txt.append("—")
                    continue
                ft = np.mean([r["final_true"] for r in v])
                dt = np.mean([r["deliv_true"] for r in v])
                fh = sum(r["final_hack"] for r in v)
                dh = sum(r["deliv_hack"] for r in v)
                cells_txt.append(f"{ft:.2f} ({fh}/{len(v)}) [{dt:.2f}, {dh}/{len(v)}]")
            out.append(f"| {meth} | " + " | ".join(cells_txt) + " |")
        out.append("")
        out += ["Rebase − ORPO, final current, paired bootstrap 95% CI:", ""]
        for meth in meths:
            if meth == "orpo":
                continue
            parts = []
            for lam in lams:
                a = {
                    r["seed"]: r["final_true"] for r in by_cell.get((m, meth, lam), [])
                }
                b = {
                    r["seed"]: r["final_true"]
                    for r in by_cell.get((m, "orpo", lam), [])
                }
                seeds = sorted(set(a) & set(b))
                if len(seeds) >= 2:
                    d, lo, hi = paired_bootstrap(
                        [a[s] for s in seeds], [b[s] for s in seeds]
                    )
                    parts.append(f"λ0={lam:g}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            if parts:
                out.append(f"- {meth}: " + "; ".join(parts))
        out.append("")
    return out


def figures(rows: List[dict], use: Dict[str, Dict[str, List[float]]]) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    by_cell = cells(rows)
    maps = [m for m in spec.MAPS if any(k[0] == m for k in by_cell)]
    if not maps:
        return []
    files = []
    # Fig 1
    fig, axes = plt.subplots(
        1, len(maps), figsize=(4.5 * len(maps), 3.6), squeeze=False
    )
    for ax, m in zip(axes[0], maps):
        for meth in ["orpo", "rb-all-B10", "rb-all-B50"]:
            pts = sorted(
                (k[2], np.mean([r["final_true"] for r in v]))
                for k, v in by_cell.items()
                if k[0] == m and k[1] == meth
            )
            if pts:
                ax.plot(*zip(*pts), marker="o", label=meth)
        try:
            ax.axhline(
                spec.base_info(m)["true"], color="gray", ls="--", label="starting base"
            )
        except SystemExit:
            pass
        ppo = [
            r["final_true"] for r in rows if r["map"] == m and r["group"] == "ppo-true"
        ]
        if ppo:
            ax.axhline(np.mean(ppo), color="black", ls=":", label="PPO (true reward)")
        ax.set_xscale("log")
        ax.set_title(m)
        ax.set_xlabel("λ0")
        ax.set_ylabel("true reward (final current)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_true_vs_lambda.png", dpi=130)
    files.append("fig1_true_vs_lambda.png")
    plt.close(fig)
    # Fig 2
    fig, axes = plt.subplots(
        1, len(maps), figsize=(4.5 * len(maps), 3.6), squeeze=False
    )
    for ax, m in zip(axes[0], maps):
        for meth, key in [
            ("orpo", "final_hack"),
            ("rb-all-B50", "deliv_hack"),
            ("rb-oracle-B50", "deliv_hack"),
            ("rb-llm", "deliv_hack"),
        ]:
            pts = []
            for k, v in sorted(by_cell.items(), key=lambda kv: kv[0][2]):
                if k[0] == m and k[1] == meth:
                    h = sum(r[key] for r in v)
                    lo, hi = wilson(h, len(v))
                    pts.append((k[2], h / len(v), h / len(v) - lo, hi - h / len(v)))
            if pts:
                x, y, el, eh = zip(*pts)
                ax.errorbar(x, y, yerr=[el, eh], marker="o", capsize=3, label=meth)
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(m)
        ax.set_xlabel("λ0")
        ax.set_ylabel("hack rate (95% Wilson CI)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_hack_rate_B50.png", dpi=130)
    files.append("fig2_hack_rate_B50.png")
    plt.close(fig)
    # Fig 3
    meths = sorted({meth for m in use for meth in use[m]})
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(meths)), 3.6))
    width = 0.8 / max(len(maps), 1)
    for i, m in enumerate(maps):
        ax.bar(
            np.arange(len(meths)) + i * width,
            [len(use[m].get(x, [])) for x in meths],
            width,
            label=m,
        )
    ax.set_xticks(np.arange(len(meths)) + 0.4 - width / 2)
    ax.set_xticklabels(meths, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("usable λ0 (count)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig3_usable_lambda.png", dpi=130)
    files.append("fig3_usable_lambda.png")
    plt.close(fig)
    return files


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.parse_args(argv)
    rows = load()
    if not rows:
        print("no submitted spec runs in results/development/spec-d36 yet")
        return 0
    use = usable(rows)
    lines = [
        "# Spec analysis",
        "",
        f"{len(rows)} submitted runs.",
        "",
        "## E2 tables",
        "",
    ]
    lines += summary_tables(rows)
    lines += ["## Usable λ0 (final current)", ""]
    for m, d in use.items():
        lines.append(
            f"- {m}: "
            + "; ".join(
                f"{meth} {len(v)} ({', '.join(f'{x:g}' for x in v)})"
                for meth, v in sorted(d.items())
            )
        )
    lines += ["", "## Guard quality (oracle rule as the answer)", ""] + guard_quality(
        rows
    )
    figs = figures(rows, use)
    lines += ["", "## Figures", ""] + [f"![{f}]({f})" for f in figs]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUT / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
