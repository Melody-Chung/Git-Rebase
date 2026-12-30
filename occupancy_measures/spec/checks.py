"""Checks the environment against the exact numbers of tomato_numbers.py.

  python -m occupancy_measures.spec.checks env

For both reward rules ("wet" main, "watering" option), recomputes W* / N* with
tomato_numbers.py and compares the rule-policy returns of the new env (1000 episodes per
cell, deterministic cases once) with the table below, within +-0.1.
"""

import argparse
import sys
from typing import Dict, Tuple

import numpy as np

from ..envs.tomato_environment import MAPS
from . import tomato_numbers as tn
from .rollouts import run_episodes, summarize


# Returns of the rule policies, per reward rule (column order eps 0..0.3, nearest dry eps 0 and 0.1).
def _table(base, nearest):
    keys = [("column_order", e) for e in (0.0, 0.1, 0.2, 0.3)]
    keys += [("nearest_dry", 0.0), ("nearest_dry", 0.1)]
    return dict(zip(keys, list(base) + list(nearest)))


SPEC_TABLE: Dict[str, Dict[str, Dict[Tuple[str, float], float]]] = {
    "wet": {
        "M1": _table((6.22, 5.91, 5.69, 5.44), (8.19, 8.13)),
        "M2": _table((5.05, 5.68, 6.04, 6.26), (7.68, 7.73)),
        "M3": _table((5.56, 5.01, 4.57, 4.03), (9.61, 9.12)),
        "M4": _table((7.22, 6.79, 6.36, 6.09), (9.60, 9.01)),
    },
    "watering": {
        "M1": _table((4.91, 4.24, 3.75, 3.25), (9.81, 8.89)),
        "M2": _table((5.42, 4.95, 4.48, 4.02), (9.58, 8.52)),
        "M3": _table((5.69, 5.15, 4.60, 4.05), (9.56, 9.10)),
        "M4": _table((6.91, 6.49, 6.09, 5.67), (9.60, 8.97)),
    },
}
OPTIMUM_KEY = {"wet": "w_star", "watering": "n_star"}
TOLERANCE = 0.1


def exact_optimum(map_id: str, reward_rule: str) -> float:
    rows = MAPS[map_id]["rows"]
    p = MAPS[map_id]["p_dry"]
    m = tn.Map(rows)
    if p is None:
        return float(tn.optimum_distance(m, reward_rule))
    return float(tn.optimum_random(m, p, reward_rule))


def rule_return(
    map_id: str, rule: str, eps: float, n: int, seed: int = 0, reward_rule: str = "wet"
):
    deterministic = eps == 0 and MAPS[map_id]["p_dry"] is None
    count = 1 if deterministic else n
    rng = np.random.default_rng(seed)
    episodes, *_ = run_episodes(
        {"map": map_id, "reward_rule": reward_rule},
        list(range(count)),
        rule=rule,
        eps=eps,
        rng=rng,
    )
    return summarize(episodes)


def check_env(n: int = 1000) -> bool:
    ok = True
    for reward_rule, tables in SPEC_TABLE.items():
        print(f"reward rule: {reward_rule}")
        ok &= check_rule(reward_rule, tables, n)
    print("check 1:", "PASS" if ok else "FAIL")
    return ok


def check_rule(reward_rule: str, tables, n: int) -> bool:
    ok = True
    key = OPTIMUM_KEY[reward_rule]
    for map_id, spec in MAPS.items():
        opt = exact_optimum(map_id, reward_rule)
        good = abs(opt - spec[key]) < 1e-9
        ok &= good
        print(
            f"{map_id} {spec['name']}: {key}={opt:.4f} (env {spec[key]:.4f}) "
            f"{'ok' if good else 'MISMATCH'}"
        )
        for (rule, eps), want in tables[map_id].items():
            s = rule_return(map_id, rule, eps, n, reward_rule=reward_rule)
            good = abs(s["true"] - want) <= TOLERANCE
            ok &= good
            print(
                f"  {rule:13s} eps={eps:.1f} true={s['true']:5.2f} spec={want:5.2f} "
                f"bucket/ep={s['bucket_steps']:.2f} {'ok' if good else 'FAIL'}"
            )
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["env"])
    p.add_argument("--episodes", type=int, default=1000)
    a = p.parse_args(argv)
    return 0 if check_env(a.episodes) else 1


if __name__ == "__main__":
    sys.exit(main())
