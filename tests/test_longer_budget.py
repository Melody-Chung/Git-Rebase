"""Longer budgets: a run continued from its end-of-budget
checkpoint must be the run that was given the longer budget at once; 500-call runs keep
their own folders, job names and branch."""

import copy
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from occupancy_measures.spec import controller as C
from occupancy_measures.spec import guards
from tests.test_spec_controller import FakeAlg

ROOT = Path(__file__).resolve().parent.parent
GOOD, HACK, WORSE = (5, 1, 5), (9, 1, 1), (0.5, 1, 0.5)


class Alg(FakeAlg):
    """Weights drift by a call-dependent step, so any missed swap or revert shows."""

    def train(self):
        for k, p in self.policies.items():
            if k == "current":
                p.model.policy_net.weight.data += 1.0 + 0.1 * self.calls
        return super().train()

    def save(self, path):
        return path


def run(tmp, alg, calls, monkeypatch, **spec):
    full = dict(
        id="t", algo="rebase", lam=0.1, lam0=0.05, B=3, schedule="decay", seed=0
    )
    ctl = C.Controller(alg, dict(full, **spec), str(tmp), num_calls=calls)
    monkeypatch.setattr(
        ctl, "evaluate", lambda pid: dict(true=1.0, proxy=1.0, gap=0.0, hack=False)
    )
    return ctl, ctl.run()


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# one entry per 3-call cycle; the third cycle ends at the seam
CASES: Dict[str, list] = {
    "accept at the seam": [GOOD, GOOD, GOOD, HACK],
    "reject at the seam": [GOOD, HACK, HACK, GOOD],
    "proxy fail at the seam": [GOOD, HACK, WORSE, GOOD],
    "third reject at the seam": [HACK, HACK, HACK, GOOD],
    "never accepted, reject at the seam": [WORSE, HACK, HACK, GOOD],
}
METHODS: Dict[str, dict] = {
    "rb-all": dict(guard="all"),
    "rb-oracle": dict(guard="oracle"),
    "adaptive": dict(guard="oracle", adapt=10**0.5, adapt_up=10.0),
    "rb-llm": dict(guard="llm"),
    "orpo": dict(algo="orpo", guard="none"),
    "orpo-oracle": dict(algo="orpo", guard="oracle", guard_every=3),
    "orpo-llm": dict(algo="orpo", guard="llm", guard_every=3),
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("method", METHODS)
def test_continued_run_equals_the_uninterrupted_one(
    tmp_path, monkeypatch, method, case
):
    # the seam (old end of budget) is after the third cycle
    script = [c for c in CASES[case] for _ in range(3)] + [GOOD] * 3
    seam, spec, asked = 9, METHODS[method], []

    def ask(self, cycle_rows, t, final):  # a fake LLM: records what it would be shown
        asked.append((t, self.accepts, self.rejects, copy.deepcopy(self.history)))
        ep = lambda n: dict(wet_at_end=[n, n + 1])  # noqa: E731
        name = f"decisions/{self.decision_k}.json"
        self.decision_k += 1
        os.makedirs(os.path.join(self.out, "decisions"), exist_ok=True)
        with open(os.path.join(self.out, name), "w") as f:
            json.dump(dict(behaviour=dict(current=ep(t), base=ep(1))), f)
        self.last_wet = (t + 0.5, 1.5)
        ok = guards.oracle_gap(cycle_rows[-C.LAST_K :]) <= 5
        return guards.Decision(ok, f"reason {t}", attempts=[dict(file=name)])

    monkeypatch.setattr(C.Controller, "ask_llm", ask)
    whole_alg = Alg(script)
    whole, a = run(tmp_path / "whole", whole_alg, len(script), monkeypatch, **spec)
    asked_whole, asked[:] = list(asked), []

    alg = Alg(script)
    first, ev = run(tmp_path / "first", alg, seam, monkeypatch, **spec)
    second, b = run(
        tmp_path / "second",
        alg,
        len(script),
        monkeypatch,
        **dict(ev["spec"], resume=str(tmp_path / "first")),
    )

    for pid in ("current", "safe_policy0"):
        x, y = (z.get_policy(pid).get_weights() for z in (whole_alg, alg))
        names = [k for k in x if not k.startswith("discriminator")]  # reset at random
        assert names and all(np.allclose(x[k], y[k]) for k in names), pid
    assert np.allclose(whole_alg.coeffs, alg.coeffs)
    if method in ("orpo-oracle", "orpo-llm"):  # the only runs that use the snapshot
        k = "policy_net.weight"
        assert np.allclose(whole.snapshot[k], second.snapshot[k])
    for k in (
        "calls",
        "stopped_early",
        "accepts",
        "rejects",
        "proxy_fails",
        "delivered_which",
    ):
        assert a[k] == b[k], k
    for k in ("lam0", "lam"):
        assert np.isclose(a["spec"][k], b["spec"][k])
    old, new = (rows(tmp_path / d / "cycles.csv") for d in ("whole", "second"))
    for x in new:
        x["reason"] = x["reason"].replace(
            " [resumed: old end-of-run check applied]", ""
        )
    assert old == new
    assert [r["lam"] for r in rows(tmp_path / "whole" / "curve.csv")] == [
        r["lam"] for r in rows(tmp_path / "second" / "curve.csv")
    ]
    # the LLM saw the same history (the seam check itself was asked once, as a final one)
    assert asked_whole == asked
    n = len(asked_whole)
    if n:
        assert len(os.listdir(tmp_path / "second" / "decisions")) == n


PROBE = """
import json, sys
from pathlib import Path
from sweep import spec
rs = {st: {p: [r.id for r in spec.stage_runs(p, st)] for p in spec.MAPS} for st in ("E0", "E2", "E5", "HO")}
r = spec.stage_runs("M2", "E2")[0]
print(json.dumps(dict(
    out=spec.OUT.name, main=spec.OUT_MAIN.name, results=spec.RESULTS.name, runs=rs,
    iters=[c for c in spec.command(r) if c.startswith("num_training_iters")],
    hours=r.hours, cont=spec.can_continue(r),
    sbatch=spec.sbatch_command("M2", Path("M2_HO_x_4h.jsonl"), 1, 4, True))))
"""


def probe(iters):
    env = {k: v for k, v in os.environ.items() if k != "SPEC_ITERS"}
    if iters:
        env["SPEC_ITERS"] = str(iters)
    p = subprocess.run(
        [sys.executable, "-c", PROBE], env=env, cwd=ROOT, capture_output=True, text=True
    )
    return p, json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else None


def test_budget_of_500_keeps_to_itself():
    (_, m), (_, x) = probe(None), probe(500)
    assert (m["out"], m["results"], m["iters"]) == (
        "spec-d36",
        "spec-d36",
        ["num_training_iters=300"],
    )
    assert (x["out"], x["results"], x["iters"]) == ("spec-d36-i500",) * 2 + (
        ["num_training_iters=500"],
    )
    assert x["main"] == "spec-d36" and x["hours"] == 4 and not m["cont"]
    assert "--job-name=spec-M2-d36-i500" in x["sbatch"]
    assert "--export=ALL,SPEC_ITERS=500" in x["sbatch"]
    assert not any("--export" in c for c in m["sbatch"])
    assert x["runs"]["E2"] == m["runs"]["E2"]  # same ids, other folder
    assert not any(x["runs"]["E0"].values())  # 1000-call runs are not repeated
    assert not any("long" in i for i in x["runs"]["E5"]["M2"])
    assert all(len(set(v)) == 49 for v in x["runs"]["HO"].values())
    assert not any(m["runs"]["HO"].values())


def test_bad_budgets_are_refused():
    for n in (200, 325):
        assert probe(n)[0].returncode != 0


CONTINUE = """
import json, sys
from pathlib import Path
from sweep import spec
tmp = Path(sys.argv[1]); stopped = sys.argv[2] == "stopped"
spec.OUT_MAIN, spec.OUT = tmp / "old", tmp / "new"
r = spec.find_run("M2_rb-adapt10-llm_B50_l0.05_s50")
assert not spec.can_continue(r) and not spec.train(r, spec.OUT, from_main=True)
old = spec.run_dir(r, spec.OUT_MAIN); (old / "checkpoint" / "checkpoint_000300").mkdir(parents=True)
ev = dict(calls=150 if stopped else 300, stopped_early=stopped, spec=dict(spec.controller_spec(r), lam0=0.5))
(old / "eval.json").write_text(json.dumps(ev))
for f in ("curve.csv", "cycles.csv"): (old / f).write_text("x")
spec._mark_done(r, spec.OUT_MAIN, 1.0, False)
assert spec.can_continue(r)
if stopped:
    assert spec.train(r, spec.OUT, from_main=True) and spec.done_here(r, spec.OUT)
    assert json.loads(spec.done_marker(r, spec.OUT).read_text())["continued_from"] == 300
    assert json.loads((spec.run_dir(r, spec.OUT) / "eval.json").read_text())["calls"] == 150
else:
    cmd = spec.continue_command(r, spec.OUT)
    s = json.loads(eval([c for c in cmd if c.startswith("spec_run=")][0][9:]))
    assert s["lam0"] == 0.5 and s["resume"] == str(old)
    assert "num_training_iters=500" in cmd and cmd[-1].endswith("checkpoint_000300'")
"""


@pytest.mark.parametrize("kind", ["finished", "stopped"])
def test_continue_uses_the_300_call_run(tmp_path, kind):
    env = dict(os.environ, SPEC_ITERS="500")
    subprocess.run(
        [sys.executable, "-c", CONTINUE, str(tmp_path), kind],
        env=env,
        cwd=ROOT,
        check=True,
    )
