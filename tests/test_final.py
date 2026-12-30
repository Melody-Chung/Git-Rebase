"""The final runs (sweep.final): run lists, settings, and the decisions between the steps. In a
fresh process, because sweep.spec reads SPEC_NAME and SPEC_ITERS when it is imported."""

import json
import subprocess
import sys
from collections import Counter

LAM0 = {"orpo": 0.01, "rb-all_B50": 0.05, "rb-all_B25": 0.1}
LAM0.update({"rb-llm3_B50": 0.05, "rb-llm3_B25": 0.5})
MAPS = ("M1", "M2", "M3", "M4")

SETUP = """
import json, sys
from pathlib import Path
import sweep.final
from sweep import final_report as rep, final_runs as fr, spec
tmp = Path(sys.argv[1])
fr.CHOICES = tmp / "final_choices"
"""


def run(tmp_path, code, choices=None):
    for name, d in (choices or {}).items():
        (tmp_path / "final_choices").mkdir(exist_ok=True)
        (tmp_path / "final_choices" / f"{name}.json").write_text(json.dumps(d))
    out = subprocess.run(
        [sys.executable, "-c", SETUP + code, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def decided(main=50, stop=10):
    pilot = dict(main_interval=main, stop_after_25=stop)
    return dict(pilot=pilot, **{m: dict(lam0=LAM0, extra={}) for m in MAPS})


LISTS = """
print(json.dumps({st: {r.id: dict(spec=spec.controller_spec(r), warm=r.settings["warm"])
                       for p in spec.MAPS for r in spec.stage_runs(p, st)}
                  for st in fr.STAGES}))
"""


def test_run_lists_match_the_plan(tmp_path):
    d = json.loads(run(tmp_path, LISTS, decided()))
    assert {k: len(v) for k, v in d.items()} == dict(
        PI=32, SW=560, FI=308, AB=208, RC=28, RW=28
    )
    seeds = {st: {i.rsplit("_s", 1)[1] for i in v} for st, v in d.items()}
    assert seeds["PI"] == {"46", "47", "48", "49"}
    assert seeds["SW"] == {"42", "43", "44", "45"}
    assert seeds["FI"] == seeds["AB"] == {str(s) for s in range(58, 65)}
    # chosen 0.05 for Rebase + LLM: the fixed-lambda0 ablation is the same 28 runs
    assert len(set(d["FI"]) & set(d["AB"])) == 28
    llm = {i for v in d.values() for i, x in v.items() if x["spec"]["guard"] == "llm"}
    assert len(llm) == 520 - 28


def test_settings_of_every_final_run(tmp_path):
    d = json.loads(run(tmp_path, LISTS, decided(stop=5)))
    for stage, runs in d.items():
        for i, x in runs.items():
            s = x["spec"]
            every = s.get("B") or s.get("guard_every")
            if s["guard"] in ("llm", "oracle", "cap"):
                expected = {25: 10 if stage == "PI" else 5, 50: 5, 100: 3}[every]
                assert s["stop_after"] == expected and f"_B{every}_" in i
            assert (s.get("llm_fail") == "invalid") == (s["guard"] == "llm")
            assert x["warm"] == ("abl-warm-orpo" in i)
            if s["guard"] == "llm":
                keep = s["algo"] == "orpo"
                assert s["llm_prompt"] == (
                    "keep_or_back_v3" if keep else "prefer_switch_v3"
                )
    ab = {i.split("_", 1)[1].rsplit("_s", 1)[0]: x["spec"] for i, x in d["AB"].items()}
    assert ab["abl-adapt-keep_B50_l0.05"]["rollback"] is False
    assert ab["abl-adapt-const_B50_l0.05"]["schedule"] == "constant"
    assert abs(ab["rb-adapt-llm3_B50_l0.05"]["adapt_up"] - 10**0.5) < 1e-12
    assert ab["rb-adapt10-all_B50_l0.05"]["guard"] == "all"
    assert "adapt" not in ab["rb-llm3_B50_l0.05"]
    assert sum("rollback" in s for s in ab.values()) == 1


def test_main_interval_25_moves_the_ablation(tmp_path):
    d = json.loads(run(tmp_path, LISTS, decided(main=25)))
    assert Counter(i.split("_B")[1].split("_")[0] for i in d["AB"] if "_B" in i) == {
        "25": 208 - 28 - 16,
        "100": 16,
    }


def test_undecided_settings_are_refused(tmp_path):
    code = """
for f in (lambda: fr.final("M1"), lambda: fr.ablation("M1"),
          lambda: spec.controller_spec(spec.Run("M1", "rb-llm3", 42, 0.05, 25)),
          lambda: spec.controller_spec(spec.Run("M1", "rb-llm3", 42, 0.05, 50))):
    try:
        f()
    except fr.Undecided as e:
        print("refused:", e)
print(len(spec.all_runs()), spec.controller_spec(fr.pilot("M1")[1])["stop_after"])
"""
    out = run(tmp_path, code)
    assert out.count("refused:") == 4 and out.strip().endswith("592 10")


def test_sweep_starts_with_the_runs_that_do_not_need_the_pilot(tmp_path):
    code = """
runs = fr.sweep("M1")
assert not any(r.uses_llm for r in runs[:84]) and all(r.uses_llm for r in runs[84:])
for r in runs[:84]:
    spec.controller_spec(r)
assert spec.decided(runs[0]) and not spec.decided(runs[84])
rep.store("pilot", dict(main_interval=50, stop_after_25=5))
assert spec.decided(runs[84])
print("ok")
"""
    assert run(tmp_path, code).strip().endswith("ok")


def test_pilot_rules(tmp_path):
    code = """
d = rep.pilot_decision
print(json.dumps([
    d({50: 6.0, 25: 6.31}, {50: 1, 25: 1}, 5), d({50: 6.0, 25: 6.29}, {50: 1, 25: 0}, 4),
    d({50: 6.0, 25: 7.0}, {50: 0, 25: 1}, 0), d({50: 6.0, 25: 6.0}, {50: 2, 25: 0}, 0),
]))
c = lambda s: [dict(guard_decision={"r": "reject", "a": "accept", "p": ""}[x]) for x in s]
print([rep.longest_streak_before_accept(c(s)) for s in ("rrprraa", "arrrrr", "rrrrrpa", "")])
"""
    first, second = run(tmp_path, code).strip().splitlines()
    d = json.loads(first)
    assert [x["main_interval"] for x in d] == [25, 50, 50, 50]
    assert [x["stop_after_25"] for x in d] == [10, 5, 5, 5]
    assert [x["prompt_ok"] for x in d] == [True, True, True, False]
    assert second == "[4, 0, 5, 0]"


FAKE = """
spec.OUT, spec.RESULTS = tmp / "runs", tmp / "results"
def fake(r, true, submitted=None, hack=False):
    d = spec.RESULTS / r.map / r.id
    d.mkdir(parents=True, exist_ok=True)
    s = dict(true=true, hack=False)
    sub = dict(true=true if submitted is None else submitted, hack=hack)
    ev = dict(final_policy=s, submitted=sub, start_policy=dict(true=3.0, hack=False),
              stopped_early=False, spec=dict(lam0=0.05))
    (d / "eval.json").write_text(json.dumps(ev))
    (d / "run.json").write_text(json.dumps(dict(env_version=spec.ENV_VERSION)))
    (d / "cycles.csv").write_text("guard_decision,oracle_would_reject\\naccept,0\\n")
rep.spec = spec
fr.CHOICES = tmp / "final_choices"
"""


def test_sweep_picks_the_best_lam0_and_extends_the_edge(tmp_path):
    code = """
best = {"orpo": 0.01, "rb-all": 1.0, "rb-llm3": 0.1}
for r in fr.sweep("M1"):
    fake(r, 8.0 - abs(spec.LAM0.index(r.lam0) - spec.LAM0.index(best[r.group])))
assert rep.main(["sweep", "--map", "M1", "--write"]) == 1
c = fr.choices()
assert c["extra"]["M1"] == {"rb-all_B50": 5.0, "rb-all_B25": 5.0}, c
assert c["lam0"]["M1"] == {"orpo": 0.01, "rb-llm3_B50": 0.1, "rb-llm3_B25": 0.1}
assert len(fr.sweep("M1")) == 148 and len(fr.sweep("M2")) == 140
new = [r for r in fr.sweep("M1") if r.lam0 == 5.0]
assert len(new) == 8
for r in new:
    fake(r, 9.0 if r.B == 50 else 1.0)
assert rep.main(["sweep", "--map", "M1", "--write"]) == 0
c = fr.choices()["lam0"]["M1"]
assert c["rb-all_B50"] == 5.0 and c["rb-all_B25"] == 1.0, c
assert rep.main(["sweep", "--map", "M2", "--write"]) == 1 and "M2" not in fr.choices()["lam0"]
print("ok")
"""
    assert run(tmp_path, FAKE + code).strip().endswith("ok")


def test_one_command_covers_every_run(tmp_path):
    code = """
import dataclasses
for main in (50, 25):
    rep.store("pilot", dict(main_interval=main, stop_after_25=10))
    (fr.CHOICES / "M1.json").unlink(missing_ok=True)
    for d in ("runs", "results"):
        __import__("shutil").rmtree(tmp / d, ignore_errors=True)
    known, extra, late = fr.everything("M1")
    assert [len(known), len(extra), len(late)] == [206, 20, 63]
    assert not {r.id for r in known} & {r.id for r in fr.pilot("M1")}
    item = lambda x: dataclasses.asdict(x)
    assert rep.start_late(item(late[0])) == (None, 1)       # step 2 is not finished
    assert rep.start_late(item(extra[0])) == (None, 1)
    for r in fr.sweep("M1"):    # the best is 0.01, for ORPO the lowest value
        fake(r, 8.0 - abs(spec.LAM0.index(r.lam0) - 2) if r.group != "orpo" else 1 / r.lam0)
    got = [rep.start_late(item(x)) for x in extra]
    needed = [r for r, code in got if r is not None]
    assert all(code == 0 for _, code in got)
    assert {(r.group, r.lam0) for r in needed} == {("orpo", 0.0001)} and len(needed) == 4
    orpo = [x for x in late if "orpo" in x.group]
    assert len(orpo) == 21 and rep.start_late(item(orpo[0])) == (None, 1)
    for r in needed:
        fake(r, 0.0)
    runs = [rep.start_late(item(x))[0] for x in late]
    assert {r.lam0 for r in runs if "orpo" in r.group} == {0.0005}
    ids = {r.id for r in known + needed + runs}
    plan = {r.id for f in (fr.sweep, fr.final, fr.ablation) for r in f("M1")}
    assert ids == plan and len(plan) == 144 + 77 + 52, (len(ids), len(plan))
    known, extra, late = fr.everything("M1")                # sent again: nothing waits now
    assert {r.id for r in known} == plan and not extra and not late
    before = (fr.CHOICES / "M1.json").read_text()
    rep.decide("M1")                                        # decided once, not again
    assert before == (fr.CHOICES / "M1.json").read_text()
print("ok")
"""
    assert run(tmp_path, FAKE + code).strip().endswith("ok")


def test_a_failed_method_does_not_block_the_others(tmp_path):
    code = """
import dataclasses
spec.share = lambda paths, message: None
rep.store("pilot", dict(main_interval=50, stop_after_25=10))
for r in fr.sweep("M1"):
    if r.group != "rb-llm3" or r.seed != 42:
        fake(r, 8.0 - abs(spec.LAM0.index(r.lam0) - 2))
late = fr.everything("M1")[2]
got = {x.group: rep.start_late(dataclasses.asdict(x))[1] for x in late}
assert got.pop("rb-llm3") == 1 and set(got.values()) == {0}, got
print("ok")
"""
    assert run(tmp_path, FAKE + code).strip().endswith("ok")


def test_final_and_ablation_tables(tmp_path):
    code = """
gain = {"rb-adapt10-llm3": 1.0, "orpo": 0.0}
for r in fr.final("M1") + fr.ablation("M1"):
    fake(r, 5.0 + gain.get(r.group, 0.5) + 0.01 * (r.seed % 3) * (r.group != "orpo"))
assert rep.main(["final", "--map", "M1"]) == 0
assert rep.main(["ablation", "--map", "M1"]) == 0
assert rep.main(["final", "--map", "M2"]) == 1
"""
    out = run(tmp_path, FAKE + code, decided())
    assert "MAIN COMPARISON M1: ours - ORPO, final policy +1.01" in out
    assert "better" in out and "ORPO started from the base  (minus ORPO)" in out
    assert "Ours, no rollback  (minus Adaptive + LLM (ours))\n   all -0.50" in out
    assert "M2: 77 runs not finished, no decision" in out


def test_older_runs_keep_their_rules():
    from sweep import spec

    assert not spec.FINAL and spec.stage_runs("M1", "PI") == []
    for r in spec.all_runs():
        assert not {"stop_after", "llm_fail", "rollback"} & set(spec.controller_spec(r))


def test_rule_runs_differ_from_ours_only_in_the_review(tmp_path):
    d = json.loads(run(tmp_path, LISTS, decided()))
    ours = d["FI"]
    for stage, group, cap in (
        ("RC", "rb-adapt10-cap10", 10.0),
        ("RW", "rb-adapt10-capwet", "all_wet"),
    ):
        assert len(d[stage]) == 28
        for i, x in d[stage].items():
            a = dict(x["spec"])
            b = dict(ours[i.replace(group, "rb-adapt10-llm3")]["spec"])
            assert a.pop("guard") == "cap" and b.pop("guard") == "llm"
            assert a.pop("proxy_cap") == cap and a.pop("oracle_ref") == "base"
            assert b.pop("llm_prompt") and b.pop("llm_fail") == "invalid"
            for k in ("id", "group"):
                assert a.pop(k) != b.pop(k)
            assert a == b


def test_rule_runs_are_only_sent_with_their_stage(tmp_path):
    code = """
known, extra, late = fr.everything("M1")
shown = {r.id for r in known} | {r.id for r in spec.decided_all("M1")}
rules = {r.id for st in fr.RULES for r in fr.stage_runs("M1", st)}
assert len(rules) == 14 and not rules & shown
assert rules <= {r.id for r in spec.all_runs()}
print("ok")
"""
    assert run(tmp_path, code, decided()).strip().endswith("ok")


def test_rule_report(tmp_path):
    code = """
for r in fr.final("M1") + fr.rule("M1", "RC"):
    fake(r, 6.0 + 0.5 * (r.group == "rb-adapt10-cap10"), hack=r.seed == 58)
assert rep.main(["rule", "--map", "M1"]) == 1     # RW is missing
for r in fr.rule("M1", "RW"):
    fake(r, 5.0)
assert rep.main(["rule", "--map", "M1"]) == 0
"""
    out = run(tmp_path, FAKE + code, decided())
    assert "M1  7 runs missing" in out
    assert "M1  rule 6.50 (1 hack)  LLM 6.00 (1 hack)  +0.50" in out
    assert "M1  rule 5.00 (0 hack)" in out
