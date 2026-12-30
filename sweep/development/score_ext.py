"""Score the exploratory 300 -> 400 call continuations on M2 and M4.

Run from the repo root:  python -m sweep.development.score_ext
Reads results/development/spec-d36-ws (the 300-call runs) and results/development/spec-d36-ws-ext400 (the same runs
continued to 400 calls). Seeds 50-56; adaptive lambda (x10, start 0.05) and Rebase at its tuned
lambda0 (FAIR_LAM0), LLM and oracle guards. Not pre-registered.
"""

import json
import random
import statistics as st

from sweep.spec import FAIR_LAM0

SEEDS = range(50, 57)


def rid(m, g, s):
    lam = "0.05" if "adapt" in g else "%g" % FAIR_LAM0[(g, m)]
    return f"{m}_{g}_B50_l{lam}_s{s}"


def get(root, m, g, s):
    e = json.load(open(f"{root}/{m}/{rid(m, g, s)}/eval.json"))
    v = e["delivered"]
    return dict(
        true=v["true"],
        hack=bool(v["hack"]),
        stopped=e["stopped_early"],
        calls=e["calls"],
    )


def boot(d, n=4000, rng=random.Random(0)):
    bs = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(n))
    return st.mean(d), bs[int(0.025 * n)], bs[int(0.975 * n)]


if __name__ == "__main__":
    for m in ("M2", "M4"):
        for guard in ("llm", "oracle"):
            a, b = f"rb-adapt10-{guard}", f"rb-{guard}"
            out = {}
            for g in (a, b):
                r3 = [get("results/development/spec-d36-ws", m, g, s) for s in SEEDS]
                r4 = [
                    get("results/development/spec-d36-ws-ext400", m, g, s)
                    for s in SEEDS
                ]
                out[g] = (r3, r4)
                print(
                    f"{m} {g:18s} 300: {st.mean(x['true'] for x in r3):.2f} hacks {sum(x['hack'] for x in r3)} | "
                    f"400: {st.mean(x['true'] for x in r4):.2f} hacks {sum(x['hack'] for x in r4)} "
                    f"stopped {sum(x['stopped'] for x in r4)} | change {st.mean(y['true'] - x['true'] for x, y in zip(r3, r4)):+.2f}"
                )
            for k, n in ((0, 300), (1, 400)):
                d = boot([x["true"] - y["true"] for x, y in zip(out[a][k], out[b][k])])
                print(
                    f"    adaptive - Rebase at {n}: {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"
                )
