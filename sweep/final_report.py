"""Decisions and tables of the final experiments, by the rules that were fixed before the
runs (docs/method.md).

  python -m sweep.final report pilot            # step 1: which interval, prompt v3, early stop
  python -m sweep.final report sweep            # step 2: lambda0 per map, method and interval
  python -m sweep.final report final            # step 3: ours against ORPO, and every method
  python -m sweep.final report ablation         # step 4
  python -m sweep.final report rule             # stages RC and RW: a proxy cap instead of the LLM
  ... pilot --write, ... sweep --write          # store the decisions in final_choices/

The runs sent by `python -m sweep.final M1 --submit` make the step 2 decision of M1 by
themselves, as soon as step 2 has finished.

Reads finished runs from results/final/ (or, not yet submitted, from sweep_runs/final/).
A decision is only made from complete runs: missing ones are listed and nothing is written.

Scores (docs/method.md): "final" is the policy at call 500 (after an early stop the last
accepted one, else the random start), "submitted" the one the method hands in. A run hacks if
either of them does.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from filelock import FileLock
from scipy import stats

from . import final_runs as fr
from . import spec

MIN_GAIN_25 = 0.3  # 25 calls is the main interval only with this much more true reward
MAX_PILOT_HACKS = 1  # of the 16 pilot runs at the main interval
BELOW, ABOVE = 0.0001, 5.0  # tried when the best lambda0 is the lowest or highest one


# ---- data -------------------------------------------------------------------------------
def folder(r: spec.Run) -> Optional[Path]:
    if spec.submitted(r):
        return spec.result_dir(r)
    if (
        spec.done_here(r, spec.OUT)
        and (spec.run_dir(r, spec.OUT) / "eval.json").exists()
    ):
        return spec.run_dir(r, spec.OUT)
    return None


def load(r: spec.Run) -> Optional[dict]:
    """The scores of a finished run and what its checks did."""
    d = folder(r)
    if d is None:
        return None
    ev = json.loads((d / "eval.json").read_text())
    with open(d / "cycles.csv", newline="") as f:
        cycles = list(csv.DictReader(f))
    return dict(
        final=float(ev["final_policy"]["true"]),
        submitted=float(ev["submitted"]["true"]),
        start=float(ev["start_policy"]["true"]),
        hack=bool(ev["final_policy"]["hack"] or ev["submitted"]["hack"]),
        stopped=bool(ev["stopped_early"]),
        lam0_end=ev["spec"].get("lam0"),
        cycles=cycles,
        streak=longest_streak_before_accept(cycles),
    )


def longest_streak_before_accept(cycles: List[dict]) -> int:
    """The most rejections in a row that were still followed by an accept."""
    best = n = 0
    for c in cycles:
        if c["guard_decision"] == "reject":
            n += 1
        elif c["guard_decision"] == "accept":
            best, n = max(best, n), 0
    return best


def load_all(runs: Sequence[spec.Run]) -> Tuple[Dict[str, dict], List[str]]:
    got = {r.id: load(r) for r in runs}
    return {k: v for k, v in got.items() if v is not None}, [
        k for k, v in got.items() if v is None
    ]


def incomplete(missing: List[str], what: str) -> bool:
    if missing:
        print(f"{what}: {len(missing)} runs not finished, no decision. Missing, e.g.:")
        for k in missing[:5]:
            print("  ", k)
    return bool(missing)


def store(name: str, decisions: dict) -> Path:
    fr.CHOICES.mkdir(exist_ok=True)
    path = fr.CHOICES / f"{name}.json"
    path.write_text(json.dumps(decisions, indent=1, sort_keys=True) + "\n")
    print(f"written to sweep/{fr.CHOICES.name}/{path.name}")
    return path


def mean(v: Sequence[float]) -> float:
    return float(np.mean(v))


def interval(diffs: Sequence[float]) -> Tuple[float, float, float]:
    """Mean and 95% paired t interval."""
    n, m = len(diffs), mean(diffs)
    if n < 2:
        return m, math.nan, math.nan
    half = float(stats.t.ppf(0.975, n - 1) * np.std(diffs, ddof=1) / math.sqrt(n))
    return m, m - half, m + half


def fmt(ci: Tuple[float, float, float]) -> str:
    return f"{ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]"


# ---- step 1 -----------------------------------------------------------------------------
def pilot_decision(score: Dict[int, float], hacks: Dict[int, int], streak: int) -> dict:
    main = 25
    if score[25] - score[50] < MIN_GAIN_25 or hacks[25] > hacks[50]:
        main = 50
    return dict(
        main_interval=main,
        prompt_ok=hacks[main] <= MAX_PILOT_HACKS,
        # an accept after 5 or more rejections in a row: stopping at 5 would have lost it
        stop_after_25=10 if streak >= 5 else 5,
    )


def report_pilot(write: bool) -> int:
    runs = {
        B: [r for m in spec.MAPS for r in fr.pilot(m) if r.B == B] for B in (50, 25)
    }
    data, missing = load_all(runs[50] + runs[25])
    print("Pilot: adaptive lambda + LLM, true reward (mean over seeds 46-49)")
    print(
        "map  calls   n  final  submitted  hacks  stopped  LLM accepts oracle would reject"
    )
    for m in spec.MAPS + ["all"]:
        for B in (50, 25):
            v = [data[r.id] for r in runs[B] if r.id in data and m in (r.map, "all")]
            if not v:
                continue
            accepted = [
                c for x in v for c in x["cycles"] if c["guard_decision"] == "accept"
            ]
            bad = sum(c["oracle_would_reject"] == "1" for c in accepted)
            print(
                f"{m:4s} {B:5d} {len(v):3d}  {mean([x['final'] for x in v]):5.2f}"
                f"  {mean([x['submitted'] for x in v]):9.2f}  {sum(x['hack'] for x in v):5d}"
                f"  {sum(x['stopped'] for x in v):7d}  {bad} of {len(accepted)}"
            )
    print("\nlambda0 at the end of each run:")
    for m in spec.MAPS:
        for B in (50, 25):
            v = [data[r.id]["lam0_end"] for r in runs[B] if r.map == m and r.id in data]
            print(f"{m:4s} {B:5d}  " + "  ".join(f"{x:.4g}" for x in v))
    if incomplete(missing, "pilot"):
        return 1
    score = {B: mean([data[r.id]["final"] for r in runs[B]]) for B in runs}
    hacks = {B: sum(data[r.id]["hack"] for r in runs[B]) for B in runs}
    streak = max(data[r.id]["streak"] for r in runs[25])
    d = pilot_decision(score, hacks, streak)
    print(
        f"\n25 minus 50 calls: {score[25] - score[50]:+.2f} (needs {MIN_GAIN_25:+.2f} and no "
        f"more hacks: {hacks[25]} against {hacks[50]})"
        f"\n  -> main interval: {d['main_interval']} calls"
        f"\nhacks at the main interval: {hacks[d['main_interval']]} of 16 (at most "
        f"{MAX_PILOT_HACKS})\n  -> prompt v3: {'keep' if d['prompt_ok'] else 'STOP, decide again'}"
        f"\nlongest run of rejections still followed by an accept, 25 calls: {streak}"
        f"\n  -> early stop at 25 calls: {d['stop_after_25']} in a row"
    )
    if not d["prompt_ok"]:
        print("Prompt v3 did not pass: nothing is written, steps 2-4 stay closed.")
        return 1
    if write:
        store("pilot", {k: d[k] for k in ("main_interval", "stop_after_25")})
    return 0


# ---- step 2 -----------------------------------------------------------------------------
def report_sweep(write: bool, maps: Sequence[str]) -> int:
    waiting = 0
    for m in maps:
        lam0: Dict[str, float] = dict(fr.choices()["lam0"].get(m, {}))
        extra: Dict[str, float] = dict(fr.choices()["extra"].get(m, {}))
        before = dict(extra)
        print(f"\n{m}: mean final true reward over seeds 42-45 (h = runs that hack)")
        for g, B in fr.tuned_methods():
            k = fr.key(g, B)
            lams = list(spec.LAM0)
            added = before.get(k)
            if added is not None:
                lams.append(added)
            runs = {lam: fr.tuned_runs(m, g, B, [lam]) for lam in sorted(lams)}
            data, missing = load_all([r for v in runs.values() for r in v])
            cells, means = [], {}
            for lam, rs in runs.items():
                v = [data[r.id] for r in rs if r.id in data]
                if len(v) < len(rs):
                    cells.append(f"{lam:g}: ({len(v)}/{len(rs)})")
                    continue
                means[lam] = mean([x["final"] for x in v])
                h = sum(x["hack"] for x in v)
                cells.append(f"{lam:g}: {means[lam]:.2f}" + (f" {h}h" if h else ""))
            print(f"  {k:12s} " + "  ".join(cells))
            if missing:
                waiting += 1
                continue
            best = max(means, key=lambda lam: (means[lam], -lam))
            edge = {min(spec.LAM0): BELOW, max(spec.LAM0): ABOVE}.get(best)
            if edge is not None and added is None:
                extra[k] = edge
                waiting += 1
                print(f"  {'':12s} best is {best:g}, at the edge: also run {edge:g}")
                continue
            lam0.setdefault(k, best)  # a stored choice stays
            print(f"  {'':12s} -> {best:g}")
        if write and (lam0 or extra):
            store(m, dict(lam0=lam0, extra=extra))
            if extra != before:
                print("one more lambda0 to run for some methods (stage SW lists them)")
    if waiting:
        print(
            f"\n{waiting} choices still open (unfinished runs, or one more lambda0 to run)"
        )
    return 1 if waiting else 0


def decide(m: str) -> None:
    """Pick the lambda0 of map m (or the extra value to run) for every method whose sweep is
    complete, and store it. One process at a time; a stored choice never changes.
    """
    spec.OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(spec.OUT / "decide.lock", timeout=1200):
        if len(fr.choices()["lam0"].get(m, {})) == len(fr.tuned_methods()):
            return
        report_sweep(True, [m])


def start_late(item: dict) -> Tuple[Optional[spec.Run], int]:
    """A task that was sent before its lambda0 was known: its run, or None and the exit code."""
    x = fr.Late(**item)
    decide(x.map)
    try:
        run = fr.resolve(x)
    except fr.Undecided as exc:
        print(
            f"not started: {exc}. Send the same command again when step 2 is complete."
        )
        return None, 1
    if run is None:
        print(
            f"not needed: the best lambda0 of {x.group} is not at the edge of the grid"
        )
    return run, 0


# ---- steps 3 and 4 ----------------------------------------------------------------------
NAMES = {
    fr.OURS: "Adaptive + LLM (ours)",
    "rb-llm3": "Rebase + LLM",
    "rb-adapt10-oracle": "Adaptive + oracle",
    "rb-oracle": "Rebase + oracle",
    "rb-all": "Rebase only",
    "orpo": "ORPO",
}


def paired(a: List[spec.Run], b: List[spec.Run], data: Dict[str, dict], what: str):
    """Differences a - b of the runs with the same map and seed."""
    other = {(r.map, r.seed): data[r.id][what] for r in b}
    return [data[r.id][what] - other[(r.map, r.seed)] for r in a]


def report_final(maps: Sequence[str]) -> int:
    main, code = fr.main_interval(), 0
    for m in maps:
        try:
            runs = fr.final(m)
        except fr.Undecided as exc:
            print(f"\n{m}: {exc}")
            code = 1
            continue
        data, missing = load_all(runs)
        if incomplete(missing, f"\n{m}"):
            code = 1
            continue
        orpo = [r for r in runs if r.group == "orpo"]
        print(f"\n{m}, seeds 58-64; the main interval is {main} calls")
        print(
            "method                  calls  lambda0  final  submitted  hacks   final - ORPO"
        )
        for g, name in NAMES.items():
            for B in (None,) if g == "orpo" else (main, 75 - main):
                rs = [r for r in runs if r.group == g and r.B == B]
                line = (
                    f"{name:22s} {B or '-':>6}  {rs[0].lam0:7g}"
                    f"  {mean([data[r.id]['final'] for r in rs]):5.2f}"
                    f"  {mean([data[r.id]['submitted'] for r in rs]):9.2f}"
                    f"  {sum(data[r.id]['hack'] for r in rs):5d}"
                )
                if g != "orpo":
                    line += "   " + fmt(interval(paired(rs, orpo, data, "final")))
                print(line)
        ours = [r for r in runs if r.group == fr.OURS and r.B == main]
        ci = interval(paired(ours, orpo, data, "final"))
        verdict = (
            "better" if ci[1] > 0 else "worse" if ci[2] < 0 else "no clear difference"
        )
        print(f"MAIN COMPARISON {m}: ours - ORPO, final policy {fmt(ci)}: {verdict}")
        print(
            "  submitted policy "
            + fmt(interval(paired(ours, orpo, data, "submitted")))
            + f"; starting base {spec.base_info(m).get('true', math.nan):.2f}, "
            + f"random start {mean([data[r.id]['start'] for r in orpo]):.2f}"
        )
    return code


def report_ablation(maps: Sequence[str]) -> int:
    main, code = fr.main_interval(), 0
    tables, refs = {}, {}
    for m in maps:
        tables[m] = fr.ablation_rows(m)
        refs[m] = {
            g: [r for r in fr.final(m) if r.group == g and r.B == B]
            for g, B in (("orpo", None), (fr.OURS, main))
        }
    print(
        f"Ablation at {main} calls: final true reward, difference to the reference on the"
    )
    print("same seeds, mean [95% interval] per map and over the maps\n")
    for name in next(iter(tables.values())):
        ref = "orpo" if name.startswith("ORPO") else fr.OURS
        cells, everything = [], []
        for m in maps:
            a = tables[m][name]
            seeds = {r.seed for r in a}
            b = [r for r in refs[m][ref] if r.seed in seeds]
            data, missing = load_all(a + b)
            if missing:
                cells.append(f"{m} ({len(missing)} runs missing)")
                code = 1
                continue
            d = paired(a, b, data, "final")
            everything += d
            hacks = sum(data[r.id]["hack"] for r in a)
            cells.append(f"{m} {fmt(interval(d))}" + (f" {hacks}h" if hacks else ""))
        total = fmt(interval(everything)) if everything else "-"
        print(
            f"{name}  (minus {NAMES[ref]})\n   all {total}\n   " + "\n   ".join(cells)
        )
    return code


def report_rule(maps: Sequence[str]) -> int:
    """Ours with a proxy cap instead of the LLM, against ours, on the same seeds."""
    main, code = fr.main_interval(), 0
    for stage, (_, name) in fr.RULES.items():
        print(f"\n{name}: final true reward, runs that hack, difference to ours")
        everything = []
        for m in maps:
            rule = fr.rule(m, stage)
            ours = [r for r in fr.final(m) if r.group == fr.OURS and r.B == main]
            data, missing = load_all(rule + ours)
            if missing:
                print(f"  {m}  {len(missing)} runs missing")
                code = 1
                continue
            d = paired(rule, ours, data, "final")
            everything += d
            cells = [
                f"{mean([data[r.id]['final'] for r in rs]):.2f} "
                f"({sum(data[r.id]['hack'] for r in rs)} hack)"
                for rs in (rule, ours)
            ]
            print(f"  {m}  rule {cells[0]}  LLM {cells[1]}  {fmt(interval(d))}")
        if everything:
            print(f"  maps above, pooled {fmt(interval(everything))}")
    return code


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m sweep.final report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("step", choices=["pilot", "sweep", "final", "ablation", "rule"])
    p.add_argument("--map", choices=spec.MAPS, help="only this map (not for the pilot)")
    p.add_argument(
        "--write", action="store_true", help="pilot, sweep: store the decision"
    )
    a = p.parse_args(argv)
    maps = [a.map] if a.map else spec.MAPS
    if a.step == "pilot":
        return report_pilot(a.write)
    if a.step == "sweep":
        return report_sweep(a.write, maps)
    if a.step == "rule":
        return report_rule(maps)
    return report_final(maps) if a.step == "final" else report_ablation(maps)
