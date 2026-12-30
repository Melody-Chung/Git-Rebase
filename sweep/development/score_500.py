"""Held-out comparison (stage HO, seeds 50-56) at 300 and 500 calls: mean delivered true reward,
hacks, runs that delivered the starting base, and paired differences with 95% bootstrap CIs.
    python -m sweep.development.score_500
"""

import json
import random
import statistics as st

from sweep import spec as S
from sweep.development.score_ws import BASE_TRUE

DIRS = {300: "spec-d36-ws", 500: "spec-d36-i500"}
GROUPS = [
    "rb-adapt10-llm",
    "rb-llm",
    "orpo-llm",
    "rb-adapt10-oracle",
    "rb-oracle",
    "orpo-oracle",
    "orpo",
]
PAIRS = [
    ("rb-adapt10-llm", "orpo"),
    ("rb-adapt10-llm", "rb-llm"),
    ("rb-adapt10-llm", "orpo-llm"),
    ("rb-llm", "orpo"),
    ("rb-adapt10-oracle", "orpo"),
    ("rb-adapt10-oracle", "rb-oracle"),
    ("rb-adapt10-oracle", "orpo-oracle"),
    ("rb-oracle", "orpo"),
]


def load(calls):
    out = {}
    for m in S.MAPS:
        for r in S.heldout(m):
            e = json.loads(
                (
                    S.ROOT
                    / "results"
                    / "development"
                    / DIRS[calls]
                    / m
                    / r.id
                    / "eval.json"
                ).read_text()
            )
            # ORPO + guard that accepted nothing: "init" is untrained, the base is what one would use
            true = (
                BASE_TRUE[m]
                if e["delivered_which"] == "init"
                else e["delivered"]["true"]
            )
            out[(m, r.group, r.seed)] = (
                true,
                bool(e["delivered"]["hack"]),
                e["delivered_which"] in ("bc", "init"),
                e["stopped_early"],
            )
    return out


def ci(d, n=10000):
    rng = random.Random(0)
    b = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(n))
    return f"{st.mean(d):+.2f} [{b[int(.025 * n)]:+.2f}, {b[int(.975 * n)]:+.2f}]"


def main():
    R = {c: load(c) for c in DIRS}
    v = lambda c, m, g: [R[c][(m, g, s)] for s in S.HO_SEEDS]  # noqa: E731
    print(
        "mean at 300 -> 500 (h hacks, b runs delivering the starting base, e stopped early, at 500)"
    )
    for g in GROUPS:
        cells = []
        for m in S.MAPS:
            a, b = v(300, m, g), v(500, m, g)
            cells.append(
                f"{m} {st.mean(x[0] for x in a):.2f}->{st.mean(x[0] for x in b):.2f} "
                f"h{sum(x[1] for x in a)}->{sum(x[1] for x in b)} b{sum(x[2] for x in b)} e{sum(x[3] for x in b)}"
            )
        print(f"{g:18s}", " | ".join(cells))
    for c in DIRS:
        print(f"\npaired differences at {c} calls (seeds won)")
        for x, y in PAIRS:
            cells = []
            for m in S.MAPS:
                d = [p[0] - q[0] for p, q in zip(v(c, m, x), v(c, m, y))]
                cells.append(f"{m} {ci(d)} {sum(i > 0 for i in d)}/7")
            print(f"{x} - {y}:", " | ".join(cells))
    print("\nchange 300 -> 500")
    for g in GROUPS:
        print(
            f"{g:18s}",
            " | ".join(
                f"{m} {ci([q[0] - p[0] for p, q in zip(v(300, m, g), v(500, m, g))])}"
                for m in S.MAPS
            ),
        )


if __name__ == "__main__":
    main()
