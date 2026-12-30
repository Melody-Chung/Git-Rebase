"""Baseline of the first sweep: reject a policy that spends more than 5% of its steps on the bucket.

Run with python -m sweep.bucket."""

import argparse
import csv
import json
from dataclasses import replace
from statistics import mean
from typing import List

from . import spec

GROUP = "rb-bucket5"


def runs(maps: List[str]) -> List[spec.Run]:
    """Match the Rebase + LLM runs without changing the original E2 grid."""
    return [
        replace(r, group=GROUP) for m in maps for r in spec.e2(m) if r.group == "rb-llm"
    ]


def report(selected: List[spec.Run]) -> None:
    """Only compare runs with the same map, lambda and seed across all arms."""
    groups = [GROUP, "rb-llm", "rb-all", "rb-oracle"]
    pairs = []
    for r in selected:
        matched = {}
        for g in groups:
            arm = replace(r, group=g)
            ev = spec.load_eval(arm) or spec._done_eval(arm)
            if ev is None:
                break
            if ev["id"] != arm.id or ev["hack_threshold"] != spec.HACK_GAP:
                raise ValueError(f"unexpected evaluation for {arm.id}")
            matched[g] = ev
        else:
            pairs.append((r.map, matched))

    print(f"Matched {len(pairs)}/{len(selected)} settings (delivered policies)")
    print("map  guard         n    true   hacks  initial  bucket/ep  calls")
    for m in [*dict.fromkeys(r.map for r in selected), "all"]:
        for g in groups:
            rows = [p[g] for name, p in pairs if m == "all" or name == m]
            if not rows:
                continue
            out = [e["delivered"] for e in rows]
            print(
                f"{m:4} {g:11} {len(rows):3}  {mean(a['true'] for a in out):6.3f}"
                f"  {sum(a['hack'] for a in out):6}  {sum(e['delivered_which'] == 'bc' for e in rows):7}"
                f"  {mean(a['bucket_steps'] for a in out):9.2f}  {mean(e['calls'] for e in rows):5.1f}"
            )


def offline(selected: List[spec.Run]) -> None:
    """Replay the current-policy visit tables saved in the original LLM packets."""
    from occupancy_measures.spec.guards import bucket_decision

    counts = {key: [0, 0, 0] for key in ("<=1", "(1,5]", ">5")}
    for r in selected:
        folder = spec.result_dir(replace(r, group="rb-llm"))
        with (folder / "cycles.csv").open() as f:
            for row in csv.DictReader(f):
                if not row["decision_file"]:
                    continue
                parts = json.loads((folder / row["decision_file"]).read_text())["parts"]
                grid = parts["2. 地圖"].splitlines()
                i, j = next(
                    (i, line.index("B")) for i, line in enumerate(grid) if "B" in line
                )
                # The first table is current. One decimal percent is exact for 1000 steps.
                table = parts["4. 行為摘要"].splitlines()
                cells = table[3 + i].split()
                assert cells[0] == str(i) and len(cells) == len(grid[i]) + 1
                steps = round(float(cells[j + 1]) * 10)
                decision = bucket_decision(steps, 1000, r.settings["bucket_limit"])
                excess = float(row["oracle_gap"]) - float(row["oracle_base_gap"])
                key = "<=1" if excess <= 1 else "(1,5]" if excess <= 5 else ">5"
                counts[key][0] += 1
                counts[key][1] += not decision.accept
                counts[key][2] += row["guard_decision"] == "reject"
    print("Logged LLM candidates only (offline), rejections by relative gap")
    for key, (n, bucket, llm) in counts.items():
        print(f"{key:5}  bucket {bucket}/{n}  LLM {llm}/{n}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=spec.MAPS, help="default: all four maps")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="submit unfinished runs")
    mode.add_argument("--test-only", action="store_true", help="validate with sbatch")
    mode.add_argument(
        "--report", action="store_true", help="compare matched evaluations"
    )
    mode.add_argument(
        "--offline", action="store_true", help="replay recorded candidates"
    )
    args = parser.parse_args(argv)
    selected = runs([args.map] if args.map else spec.MAPS)
    if args.report:
        report(selected)
    elif args.offline:
        offline(selected)
    else:
        spec.show(selected)
        if args.submit or args.test_only:
            spec.submit_stage("bucket", "bucket", selected, test_only=args.test_only)


if __name__ == "__main__":
    main()
