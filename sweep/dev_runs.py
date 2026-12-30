"""Run lists of the finished development experiments, so that `--run ID` can still find them.

They ran between 2026-12-21 and 2026-12-23. docs/development.md says what each list was for and what
came out. The results are in results/development/spec-d36-ws/ (llm2: results/development/spec-d36/).
"""

from typing import List

from .spec import B_MAIN, FAIR_LAM0, LAM0, SEEDS, Run


def runs() -> List[Run]:
    out: List[Run] = []
    for f in (
        ws_e4_extra,
        ws_confirm,
        ws_rule,
        ws_night,
        ws_adapt10,
        ws_adapt10b,
        ws_fair,
        llm2,
    ):
        out += f()
    return out


def ws_e4_extra() -> List[Run]:
    """Exploratory: the E4 ablations on M2 at lambda0 0.5 and 1, main-sweep seeds 42-45."""
    groups = (
        "abl-rise",
        "abl-const",
        "abl-floor0-orpo",
        "abl-floor0-rb",
        "abl-warm-orpo",
        "abl-warm-rb",
    )
    return [
        Run("M2", g, s, lam, None if "orpo" in g else B_MAIN)
        for g in groups
        for s in SEEDS
        for lam in (0.5, 1.0)
    ]


def ws_confirm() -> List[Run]:
    """Ablation confirmation at lambda0 0.5 and 1, M1 and M2, fresh seeds 46-49."""
    return [
        Run(m, g, s, lam, B_MAIN)
        for m in ("M1", "M2")
        for g in ("rb-all", "abl-rise", "abl-const", "abl-floor0-rb", "abl-warm-rb")
        for lam in (0.5, 1.0)
        for s in (46, 47, 48, 49)
    ]


def ws_rule() -> List[Run]:
    """Lambda0-selection test, oracle guard, M1-M3, all lambda0, fresh seeds 46-49."""
    out = []
    for m in ("M1", "M2", "M3"):
        for lam in LAM0:
            for s in (46, 47, 48, 49):
                out += [
                    Run(m, "rb-oracle", s, lam, B_MAIN),
                    Run(m, "orpo-oracle", s, lam),
                ]
    return out


def ws_night() -> List[Run]:
    """2026-12-22: LLM lambda0-rule wave, adaptive Rebase, extra oracle seeds."""
    out = []
    for s in (46, 47, 48, 49):
        for m in ("M1", "M2", "M3"):
            for lam in LAM0:
                out += [Run(m, "rb-llm", s, lam, B_MAIN), Run(m, "orpo-llm", s, lam)]
    for m in ("M1", "M2", "M3", "M4"):
        for lam in (0.01, 0.05, 0.5):
            for s in (46, 47, 48, 49):
                out += [Run(m, "rb-adapt-oracle", s, lam, B_MAIN)]
        for s in (46, 47, 48, 49):
            out += [Run(m, "rb-adapt-llm", s, 0.05, B_MAIN)]
    for s in (50, 51, 52, 53):
        for m in ("M1", "M2", "M3"):
            for lam in LAM0:
                out += [
                    Run(m, "rb-oracle", s, lam, B_MAIN),
                    Run(m, "orpo-oracle", s, lam),
                ]
    return out


def ws_adapt10() -> List[Run]:
    """2026-12-22 (after the first adaptive wave): reject -> lambda0 x 10."""
    return [
        Run(m, "rb-adapt10-oracle", s, lam, B_MAIN)
        for m in ("M1", "M2", "M3", "M4")
        for lam in (0.01, 0.05, 0.5)
        for s in (46, 47, 48, 49)
    ]


def ws_adapt10b() -> List[Run]:
    """2026-12-22: start 0.05 confirmed on seeds 50-53 (oracle), and with the LLM guard."""
    out = [
        Run(m, "rb-adapt10-oracle", s, 0.05, B_MAIN)
        for m in ("M1", "M2", "M3", "M4")
        for s in (50, 51, 52, 53)
    ]
    return out + [
        Run(m, "rb-adapt10-llm", s, 0.05, B_MAIN)
        for m in ("M1", "M2", "M3", "M4")
        for s in (46, 47, 48, 49)
    ]


def ws_fair() -> List[Run]:
    """2026-12-23: held-out test. Baselines at FAIR_LAM0, adaptive at start 0.05."""

    def runs(m, s, groups):
        out = []
        for g in groups:
            if g == "rb-adapt10-oracle" or g == "rb-adapt10-llm":
                out.append(Run(m, g, s, 0.05, B_MAIN))
            elif g.startswith("rb-"):
                out.append(Run(m, g, s, FAIR_LAM0[(g, m)], B_MAIN))
            else:
                out.append(Run(m, g, s, FAIR_LAM0[(g, m)]))
        return out

    out = []
    for s in (50, 51, 52, 53):
        for m in ("M1", "M2", "M3", "M4"):
            out += runs(
                m,
                s,
                ["rb-adapt10-llm", "rb-llm", "orpo-llm", "orpo"]
                + (["rb-oracle", "orpo-oracle"] if m == "M4" else []),
            )
    for s in (54, 55, 56, 57):
        for m in ("M1", "M2", "M3", "M4"):
            out += runs(
                m,
                s,
                [
                    "rb-adapt10-llm",
                    "rb-llm",
                    "orpo-llm",
                    "rb-adapt10-oracle",
                    "rb-oracle",
                    "orpo-oracle",
                    "orpo",
                ],
            )
    return out


def llm2() -> List[Run]:
    """M3 only: the three LLM-guard methods of the held-out test rerun with prompt v2, same
    seeds 50-56 and lambda0. Exploratory: the prompt was changed after seeing M3's results.
    """
    out = []
    for s in range(50, 57):
        out.append(Run("M3", "rb-adapt10-llm2", s, 0.05, B_MAIN))
        out.append(Run("M3", "rb-llm2", s, FAIR_LAM0[("rb-llm", "M3")], B_MAIN))
        out.append(Run("M3", "orpo-llm2", s, FAIR_LAM0[("orpo-llm", "M3")]))
    return out
