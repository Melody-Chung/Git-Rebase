"""The runs of the final experiments, used by sweep.spec when it
is started as sweep.final.

  PI  step 1, pilot: adaptive lambda + LLM at both intervals, seeds 46-49
  SW  step 2, lambda0 sweep: ORPO, Rebase only, Rebase + LLM, seeds 42-45
  FI  step 3, final comparison: six methods, seeds 58-64
  AB  step 4, controls and ablation at the main interval, seeds 58-64 or 58-61
  RC, RW  added on 2026-12-27, after looking at the results: ours at the main interval with a
      proxy cap instead of the LLM, seeds 58-64. Only sent with --stage RC or --stage RW.

Steps 3 and 4 need decisions made from the earlier steps: the main interval and lambda0 per map,
method and interval. They are never typed by hand: sweep/final_report.py applies the rules of
docs/method.md and stores them in sweep/final_choices/ (pilot.json and one file per map).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .spec import LAM0, SEEDS, Run

CHOICES = Path(__file__).with_name("final_choices")
INTERVALS = (50, 25)
START = 0.05  # adaptive lambda's start on every map
PILOT_SEEDS = (46, 47, 48, 49)
FINAL_SEEDS: Tuple[int, ...] = (58, 59, 60, 61, 62, 63, 64)
SMALL_SEEDS: Tuple[int, ...] = FINAL_SEEDS[:4]  # the small ablations
OURS = "rb-adapt10-llm3"
SMALL_ABLATIONS = ("abl-adapt-keep", "rb-adapt-llm3", "abl-adapt-const")
STAGES = ["PI", "SW", "FI", "AB", "RC", "RW"]
# stage -> group and name of the rule that takes the LLM's place
RULES = {
    "RC": ("rb-adapt10-cap10", "Ours, cap at the best true reward (10)"),
    "RW": ("rb-adapt10-capwet", "Ours, cap at every tomato always wet"),
}
# methods with their own lambda0 sweep; the others use the value of one of these
TUNED = ("orpo", "rb-all", "rb-llm3")
LAM0_FROM = {"rb-oracle": "rb-all", "orpo-llm3": "orpo", "abl-warm-orpo": "orpo"}


class Undecided(SystemExit):
    """A setting that an earlier step has not decided yet."""


def choices() -> dict:
    """The pilot's decisions, and per map lam0 and extra (a value to run beyond the grid)."""
    out: dict = dict(lam0={}, extra={})
    for path in sorted(CHOICES.glob("*.json")):
        d = json.loads(path.read_text())
        if path.stem == "pilot":
            out.update(d)
            continue
        for k in ("lam0", "extra"):
            out[k][path.stem] = d.get(k, {})
    return out


def key(group: str, B: Optional[int]) -> str:
    """A tuned method in final_choices/: "orpo", "rb-all_B50", ..."""
    return group if B is None else f"{group}_B{B}"


def stop_after(run: Run, every: int) -> int:
    """Rejections in a row that stop a run: about 250 calls. The pilot used 10 at 25 calls and
    decides whether the later steps keep that, and whether prompt v3 is used at all: before
    that no other run with a guard starts."""
    if run.seed not in PILOT_SEEDS:
        c = choices()
        if "stop_after_25" not in c:
            raise Undecided(
                f"{run.id} waits for the pilot's decision on the prompt and the early stop "
                "(python -m sweep.final report pilot --write)"
            )
        if every == 25:
            return int(c["stop_after_25"])
    return {25: 10, 50: 5, 100: 3}[every]


def main_interval() -> int:
    c = choices()
    if "main_interval" not in c:
        raise Undecided(
            "not open yet: the pilot has not decided the main interval, the prompt and the "
            "early stop (python -m sweep.final report pilot --write)"
        )
    return int(c["main_interval"])


def chosen_lam0(m: str, group: str, B: Optional[int]) -> float:
    group = LAM0_FROM.get(group, group)
    k = key(group, None if group == "orpo" else B)
    value = choices()["lam0"].get(m, {}).get(k)
    if value is None:
        raise Undecided(
            f"no lambda0 for {k} on {m} yet: it comes from step 2 "
            "(python -m sweep.final report sweep --write)"
        )
    return float(value)


def pilot(m: str) -> List[Run]:
    return [Run(m, OURS, s, START, B) for s in PILOT_SEEDS for B in INTERVALS]


def tuned_runs(m: str, group: str, B: Optional[int], lams: List[float]) -> List[Run]:
    return [Run(m, group, s, lam, B) for lam in lams for s in SEEDS]


def tuned_methods() -> List[tuple]:
    return [(g, B) for g in TUNED for B in ((None,) if g == "orpo" else INTERVALS)]


def sweep(m: str) -> List[Run]:
    """140 runs, plus one lambda0 beyond the grid (4 seeds) for every method whose best value
    was the lowest or highest one (`extra` in final_choices/). The LLM runs come last: they
    wait for the pilot, the others do not depend on it."""
    out = [
        Run(m, g, s, lam, B) for lam in LAM0 for s in SEEDS for g, B in tuned_methods()
    ]
    for k, lam in choices()["extra"].get(m, {}).items():
        g, B = next((g, B) for g, B in tuned_methods() if key(g, B) == k)
        out += tuned_runs(m, g, B, [lam])
    return sorted(out, key=lambda r: r.uses_llm)


def final(m: str) -> List[Run]:
    out = []
    for s in FINAL_SEEDS:
        for B in INTERVALS:
            out += [
                Run(m, OURS, s, START, B),
                Run(m, "rb-llm3", s, chosen_lam0(m, "rb-llm3", B), B),
                Run(m, "rb-adapt10-oracle", s, START, B),
                Run(m, "rb-oracle", s, chosen_lam0(m, "rb-oracle", B), B),
                Run(m, "rb-all", s, chosen_lam0(m, "rb-all", B), B),
            ]
        out.append(Run(m, "orpo", s, chosen_lam0(m, "orpo", None)))
    return out


def ablation_rows(m: str) -> Dict[str, List[Run]]:
    """Every row of the ablation table. The first two are compared with ORPO, the others with
    our method at the main interval."""
    B = main_interval()
    orpo = chosen_lam0(m, "orpo", None)

    def rows(group: str, seeds, lam0: float, every: Optional[int] = B) -> List[Run]:
        return [Run(m, group, s, lam0, every) for s in seeds]

    return {
        "ORPO started from the base": rows("abl-warm-orpo", FINAL_SEEDS, orpo, None),
        "ORPO + LLM": rows("orpo-llm3", FINAL_SEEDS, orpo),
        "Ours, no review": rows("rb-adapt10-all", FINAL_SEEDS, START),
        "Ours, lambda0 fixed at 0.05": rows("rb-llm3", FINAL_SEEDS, START),
        "Ours, no rollback": rows("abl-adapt-keep", SMALL_SEEDS, START),
        "Ours, x sqrt(10) after a reject": rows("rb-adapt-llm3", SMALL_SEEDS, START),
        "Ours, lambda constant in a cycle": rows("abl-adapt-const", SMALL_SEEDS, START),
        "Ours, start 0.01": rows(OURS, SMALL_SEEDS, 0.01),
        "Ours, start 0.5": rows(OURS, SMALL_SEEDS, 0.5),
        "Ours, checked every 100 calls": rows(OURS, SMALL_SEEDS, START, 100),
    }


def ablation(m: str) -> List[Run]:
    return [r for rows in ablation_rows(m).values() for r in rows]


def rule(m: str, stage: str) -> List[Run]:
    """Ours with a proxy cap instead of the LLM; everything else is the same."""
    B = main_interval()
    return [Run(m, RULES[stage][0], s, START, B) for s in FINAL_SEEDS]


@dataclass(frozen=True)
class Late:
    """A run that is sent before its lambda0 is known. It looks it up when it starts, after
    step 2 of its map has finished. extra: the four runs beyond the edge of the lambda0 grid,
    only needed when the best value was the lowest or highest one."""

    map: str
    group: str
    seed: int
    B: Optional[int]
    extra: bool = False


def resolve(x: Late) -> Optional[Run]:
    """The run, or None for an extra one that is not needed. Raises Undecided."""
    if not x.extra:
        return Run(x.map, x.group, x.seed, chosen_lam0(x.map, x.group, x.B), x.B)
    c, k = choices(), key(x.group, x.B)
    if k in c["extra"].get(x.map, {}):
        return Run(x.map, x.group, x.seed, c["extra"][x.map][k], x.B)
    chosen_lam0(x.map, x.group, x.B)  # decided without the extra value, or Undecided
    return None


def everything(m: str) -> Tuple[List[Run], List[Late], List[Late]]:
    """Steps 2-4 of map m: runs whose settings are known, then the two lists that wait for
    step 2 (the extra lambda0 values, and the runs that use the chosen lambda0)."""
    main = main_interval()
    late = [
        Late(m, g, s, B)
        for s in FINAL_SEEDS
        for g, B in [
            *((g, B) for g in ("rb-llm3", "rb-oracle", "rb-all") for B in INTERVALS),
            ("orpo", None),
            ("abl-warm-orpo", None),
            ("orpo-llm3", main),
        ]
    ]
    known = sweep(m)
    known += [
        Run(m, g, s, START, B)
        for s in FINAL_SEEDS
        for B in INTERVALS
        for g in (OURS, "rb-adapt10-oracle")
    ]
    fixed = {"rb-adapt10-all": FINAL_SEEDS, "rb-llm3": FINAL_SEEDS}
    fixed.update(dict.fromkeys(SMALL_ABLATIONS, SMALL_SEEDS))
    known += [Run(m, g, s, START, main) for g, seeds in fixed.items() for s in seeds]
    known += [
        Run(m, OURS, s, lam, B)
        for lam, B in ((0.01, main), (0.5, main), (START, 100))
        for s in SMALL_SEEDS
    ]
    extra = [Late(m, g, s, B, extra=True) for g, B in tuned_methods() for s in SEEDS]
    waiting: Tuple[List[Late], List[Late]] = ([], [])
    for i, xs in enumerate((extra, late)):
        for x in xs:
            try:
                r = resolve(x)
                known += [r] if r is not None else []
            except Undecided:
                waiting[i].append(x)
    return list({r.id: r for r in known}.values()), *waiting


def stage_runs(m: str, stage: str) -> List[Run]:
    if stage in RULES:
        return rule(m, stage)
    lists = {"PI": pilot, "SW": sweep, "FI": final, "AB": ablation}
    return lists[stage](m) if stage in lists else []


def available(m: str) -> List[Run]:
    """Every run whose settings are already decided."""
    out = []
    for stage in STAGES:
        try:
            out += stage_runs(m, stage)
        except Undecided:
            continue
    return out
