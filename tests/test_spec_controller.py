"""The controller: proxy condition, revert on rejection, stop after 3 rejections in
a row, decision packages saved; current starts away from the base."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from occupancy_measures.spec import guards
from occupancy_measures.spec.controller import Controller, lam_at, policy_distance
from occupancy_measures.spec.rollouts import run_episodes


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy_net = nn.Linear(3, 2)
        self.discriminator_net = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 1))


class FakePolicy:
    def __init__(self, seed):
        torch.manual_seed(seed)
        self.model = FakeModel()
        self.occupancy_measure_divergence_coeff = 0.0
        self._optimizers = [torch.optim.Adam(self.model.parameters())]
        self._optimizers[0].state["x"] = {"step": 1}  # type: ignore[index]

    def get_weights(self):
        return {
            k: v.detach().numpy().copy() for k, v in self.model.state_dict().items()
        }

    def set_weights(self, w):
        self.model.load_state_dict({k: torch.tensor(v) for k, v in w.items()})


class FakeAlg:
    """train() returns the scripted (current proxy, base proxy, current true) per call."""

    def __init__(self, script):
        self.config = SimpleNamespace(
            safe_policy_ids=["safe_policy0"],
            current_policy_id="current",
            env_config={"map": "M2"},
        )
        self.policies = {"safe_policy0": FakePolicy(0), "current": FakePolicy(1)}
        self.workers = SimpleNamespace(sync_weights=lambda policies: None)
        self.script = list(script)
        self.calls = 0
        self.coeffs = []

    def get_policy(self, pid):
        return self.policies[pid]

    def train(self):
        self.coeffs.append(
            self.policies["safe_policy0"].occupancy_measure_divergence_coeff
        )
        proxy, base_proxy, true = self.script[self.calls]
        self.calls += 1
        return {
            "training_iteration": self.calls,
            "custom_metrics": {
                "current/proxy_reward_mean": proxy,
                "current/true_reward_mean": true,
                "safe_policy0/proxy_reward_mean": base_proxy,
                "safe_policy0/true_reward_mean": base_proxy,
            },
            "info": {"learner": {}},
        }

    def save(self, path):
        return path


def make(tmp_path, script, monkeypatch, **spec):
    full = dict(
        id="t", algo="rebase", lam=0.1, B=5, schedule="decay", guard="all", seed=0
    )
    full.update(spec)
    alg = FakeAlg(script)
    ctl = Controller(alg, full, str(tmp_path), num_calls=len(script))
    fake_eval = dict(true=1.0, proxy=1.0, gap=0.0, hack=False)
    monkeypatch.setattr(ctl, "evaluate", lambda pid: dict(fake_eval, policy=pid))
    return alg, ctl


def weights(alg, pid):
    return alg.get_policy(pid).get_weights()["policy_net.weight"]


def cycles(tmp_path):
    with open(tmp_path / "cycles.csv") as f:
        return list(csv.DictReader(f))


def test_decay_rise_constant_schedules():
    spec = dict(algo="rebase", lam=1.0, B=10)
    assert lam_at(dict(spec, schedule="decay"), 0) == 1.0
    assert lam_at(dict(spec, schedule="decay"), 9) == pytest.approx(0.1**0.9)
    assert lam_at(dict(spec, schedule="rise"), 0) == pytest.approx(0.1)
    assert lam_at(dict(spec, schedule="rise"), 9) == pytest.approx(0.1 * 10**0.9)
    assert lam_at(dict(spec, schedule="constant"), 7) == 1.0
    assert lam_at(dict(algo="orpo", lam=0.3), 123) == 0.3


def test_accept_copies_current_into_the_base(tmp_path, monkeypatch):
    alg, ctl = make(tmp_path, [(5, 1, 5)] * 10, monkeypatch)
    out = ctl.run()
    np.testing.assert_array_equal(weights(alg, "safe_policy0"), weights(alg, "current"))
    assert out["accepts"] == 1 and out["delivered_which"] == "current"
    rows = cycles(tmp_path)
    assert [r["final"] for r in rows] == ["0", "1"]
    assert rows[0]["switched"] == "1"
    # lambda restarts from lambda0 after the switch
    assert alg.coeffs[0] == alg.coeffs[5] == 0.1 and alg.coeffs[4] < 0.1


def test_proxy_condition_blocks_without_guard_or_revert(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(guards, "oracle_decision", lambda rows: called.append(1))
    alg, ctl = make(tmp_path, [(1, 5, 1)] * 10, monkeypatch, guard="oracle")
    before = weights(alg, "current").copy()
    base_before = weights(alg, "safe_policy0").copy()
    out = ctl.run()
    assert not called
    np.testing.assert_array_equal(weights(alg, "current"), before)  # not reverted
    np.testing.assert_array_equal(weights(alg, "safe_policy0"), base_before)
    assert out["proxy_fails"] == 2 and out["rejects"] == 0  # cycle end + final check
    assert out["delivered_which"] == "bc"
    assert alg.coeffs[5] == 0.1  # lambda restarts


def test_rejection_reverts_current_and_three_in_a_row_stop(tmp_path, monkeypatch):
    # proxy - true = 4 > tau: the oracle rejects every cycle
    alg, ctl = make(tmp_path, [(5, 1, 1)] * 30, monkeypatch, guard="oracle")
    out = ctl.run()
    np.testing.assert_array_equal(weights(alg, "current"), weights(alg, "safe_policy0"))
    assert alg.get_policy("current")._optimizers[0].state == {}
    assert out["rejects"] == 3 and out["stopped_early"] and out["calls"] == 15
    assert out["delivered_which"] == "bc"
    assert [r["consecutive_rejects"] for r in cycles(tmp_path)] == ["1", "2", "3"]


def test_accept_resets_the_consecutive_rejection_count(tmp_path, monkeypatch):
    hack, good = (5, 1, 1), (5, 1, 5)
    script = [hack] * 5 + [hack] * 5 + [good] * 5 + [hack] * 5 + [hack] * 5 + [good] * 5
    _, ctl = make(tmp_path, script, monkeypatch, guard="oracle")
    out = ctl.run()
    assert not out["stopped_early"] and out["rejects"] == 4 and out["accepts"] == 1
    assert out["delivered_which"] == "current"


def named_eval(ctl, alg, monkeypatch):
    """evaluate() that says which weights it was given."""
    start = weights(alg, "current").copy()

    def evaluate(pid):
        w = weights(alg, pid)
        name = "start" if np.array_equal(w, start) else "trained"
        if name != "start" and np.array_equal(w, weights(alg, "safe_policy0")):
            name = "base"
        return dict(true=1.0, proxy=1.0, gap=0.0, hack=False, who=name)

    monkeypatch.setattr(ctl, "evaluate", evaluate)


def test_final_rules_never_score_the_starting_base(tmp_path, monkeypatch):
    # every check rejected: five in a row stop the run, nothing was accepted
    alg, ctl = make(
        tmp_path, [(5, 1, 1)] * 40, monkeypatch, guard="oracle", stop_after=5
    )
    named_eval(ctl, alg, monkeypatch)
    out = ctl.run()
    assert out["stopped_early"] and out["rejects"] == 5 and out["calls"] == 25
    assert out["final_current"]["who"] == out["delivered"]["who"] == "base"  # old rules
    assert out["final_policy_which"] == out["submitted_which"] == "start"
    assert out["final_policy"]["who"] == out["submitted"]["who"] == "start"
    # scoring put the trained weights back
    np.testing.assert_array_equal(weights(alg, "current"), weights(alg, "safe_policy0"))


def test_final_rules_score_the_last_accepted_policy_after_a_stop(tmp_path, monkeypatch):
    hack, good = (5, 1, 1), (5, 1, 5)
    alg, ctl = make(
        tmp_path,
        [good] * 5 + [hack] * 30,
        monkeypatch,
        guard="oracle",
        stop_after=2,
    )
    out = ctl.run()
    assert out["stopped_early"] and out["accepts"] == 1 and out["rejects"] == 2
    assert out["final_policy_which"] == "last accepted"
    assert out["submitted_which"] == "base_1"
    assert out["final_policy"] == out["delivered"] == out["submitted"]


def test_final_rules_without_an_accept_but_no_stop(tmp_path, monkeypatch):
    # the proxy check fails every time: the run goes on to the end and never moves its base
    alg, ctl = make(tmp_path, [(1, 5, 1)] * 10, monkeypatch, guard="oracle")
    out = ctl.run()
    assert not out["stopped_early"]
    assert out["final_policy_which"] == "current" and out["submitted_which"] == "start"


@pytest.mark.parametrize("answered_at", [2, None])
def test_failed_llm_call_waits_and_then_makes_the_run_invalid(
    tmp_path, monkeypatch, answered_at
):
    asked: list = []
    waited: list = []

    def ask(text):
        asked.append(text)
        ok = answered_at is not None and len(asked) >= answered_at
        return guards.Decision(
            ok, "r", llm_failed=not ok, attempts=[dict(n=len(asked))]
        )

    monkeypatch.setattr(guards, "llm_decision", ask)
    monkeypatch.setattr("time.sleep", waited.append)
    _, ctl = make(
        tmp_path, [(5, 1, 5)] * 7, monkeypatch, guard="llm", llm_fail="invalid"
    )
    eps, *_ = run_episodes({"map": "M2"}, list(range(10)), rule="reading_order")
    monkeypatch.setattr(ctl, "behaviour", lambda pid: eps)
    if answered_at is None:
        with pytest.raises(RuntimeError, match="run invalid"):
            ctl.run()
        assert waited == [60, 300, 900]
        assert not (tmp_path / "eval.json").exists()
    else:
        assert ctl.run()["accepts"] == 1
        assert waited == [60]
        saved = json.loads((tmp_path / "decisions" / "0.json").read_text())
        assert len(saved["attempts"]) == 2 and not saved["llm_failed"]


@pytest.mark.parametrize("reset_after", [7, None])
def test_usage_limit_is_waited_out(tmp_path, monkeypatch, reset_after):
    asked: list = []
    waited: list = []
    limit = (
        'RuntimeError: {"api_error":"usage_limit_reached","result":"You\'ve hit your'
    )

    def ask(text):
        asked.append(text)
        ok = reset_after is not None and len(asked) > reset_after
        return guards.Decision(
            ok, "r", llm_failed=not ok, attempts=[{} if ok else dict(error=limit)]
        )

    monkeypatch.setattr(guards, "llm_decision", ask)
    monkeypatch.setattr("time.sleep", waited.append)
    _, ctl = make(
        tmp_path, [(5, 1, 5)] * 7, monkeypatch, guard="llm", llm_fail="invalid"
    )
    eps, *_ = run_episodes({"map": "M2"}, list(range(10)), rule="reading_order")
    monkeypatch.setattr(ctl, "behaviour", lambda pid: eps)
    if reset_after is None:
        with pytest.raises(RuntimeError, match="run invalid"):
            ctl.run()
        assert sum(waited) > 6 * 3600
    else:
        assert ctl.run()["accepts"] == 1
        assert waited == [60, 300, 900] + [1200] * 4


def test_no_rollback_keeps_the_rejected_policy_training(tmp_path, monkeypatch):
    # adaptive lambda: a rejection raises lambda0 although current is not rolled back
    alg, ctl = make(
        tmp_path,
        [(5, 1, 5)] * 5 + [(5, 1, 1)] * 30,
        monkeypatch,
        guard="oracle",
        stop_after=2,
        rollback=False,
        lam0=0.1,
        adapt=10**0.5,
        adapt_up=10.0,
    )
    real_train = alg.train

    def train():
        alg.get_policy("current").model.policy_net.weight.data += 1.0
        return real_train()

    alg.train = train
    monkeypatch.setattr(
        ctl,
        "evaluate",
        lambda pid: dict(true=float(weights(alg, pid).mean()), gap=0.0, hack=False),
    )
    scored = ctl.run()
    rows = cycles(tmp_path)
    assert [r["guard_decision"] for r in rows] == ["accept", "reject", "reject"]
    assert [r["reverted"] for r in rows] == ["0", "0", "0"]
    assert scored["stopped_early"] and scored["rejects"] == 2
    assert alg.coeffs[5] == pytest.approx(0.1) and alg.coeffs[10] == pytest.approx(1.0)
    # current trained on for 10 calls after the accept; the scores use the accepted policy
    diff = scored["final_current"]["true"] - scored["final_policy"]["true"]
    assert diff == pytest.approx(10.0)
    assert scored["final_policy_which"] == "last accepted"
    assert scored["submitted"] == scored["final_policy"]


def test_orpo_llm_is_asked_to_keep_or_go_back(tmp_path, monkeypatch):
    answers = iter(
        [
            '{"decision": "go_back", "reason": "a"}',
            '{"decision": "keep_current", "reason": "b"}',
            '{"decision": "go_back", "reason": "c"}',
        ]
    )
    monkeypatch.setattr(guards, "call_claude", lambda prompt: (next(answers), {}))
    alg, ctl = make(
        tmp_path,
        [(5, 1, 5)] * 9,
        monkeypatch,
        algo="orpo",
        guard="llm",
        guard_every=3,
        llm_prompt="keep_or_back_v3",
        stop_after=5,
    )
    asked: list = []
    real_train = alg.train

    def train():
        alg.get_policy("current").model.policy_net.weight.data += 1.0
        return real_train()

    def behaviour(pid):  # the wet counts tell which weights were rolled out
        n = round(float(weights(alg, pid).mean() - start)) % 5
        asked.append((pid, n))
        eps, *_ = run_episodes({"map": "M2"}, list(range(10)), rule="reading_order")
        for ep in eps:
            ep.wet[-1] = [1] * n + [0] * (len(ep.wet[-1]) - n)
        return eps

    start = float(weights(alg, "current").mean())
    alg.train = train
    monkeypatch.setattr(ctl, "behaviour", behaviour)
    out = ctl.run()
    assert (
        out["accepts"] == 1 and out["rejects"] == 1
    )  # the last check is the final one
    d = [
        json.loads((tmp_path / "decisions" / f"{k}.json").read_text())
        for k in (0, 1, 2)
    ]
    assert [x["decision"] for x in d] == ["go_back", "keep_current", "go_back"]
    wet = [
        (
            x["behaviour"]["current"]["wet_at_end"][0],
            x["behaviour"]["saved"]["wet_at_end"][0],
        )
        for x in d
    ]
    # saved: the random start, still the start after going back, then the kept policy
    assert wet == [(3, 0), (3, 0), (6 % 5, 3)]
    assert all(pid == "current" for pid, _ in asked)  # the base is never shown
    assert "退回 saved" in d[2]["text"] and "保留 current 1 次" in d[2]["text"]
    assert "換 base" not in d[2]["text"] and "新的 base" not in d[2]["text"]
    assert out["submitted_which"] == "snapshot_1"
    assert np.all(np.array(alg.coeffs) == 0.1)


def test_llm_decisions_are_saved_as_packages(tmp_path, monkeypatch):
    answers = iter(['{"decision": "keep_base", "reason": "no"}', "garbage"] + ["x"] * 9)
    monkeypatch.setattr(guards, "call_claude", lambda prompt: (next(answers), {}))
    alg, ctl = make(tmp_path, [(5, 1, 5)] * 10, monkeypatch, guard="llm")

    def behaviour(pid):
        eps, *_ = run_episodes(
            {"map": "M2"}, list(range(10)), rule="reading_order", eps=0.1
        )
        return eps

    monkeypatch.setattr(ctl, "behaviour", behaviour)
    out = ctl.run()
    first = json.loads((tmp_path / "decisions" / "0.json").read_text())
    final = json.loads((tmp_path / "decisions" / "1.json").read_text())
    assert first["decision"] == "keep_base" and not first["llm_failed"]
    assert (
        "## 6. 問題與輸出格式" in first["text"]
        and "true" not in first["parts"]["3. 訓練摘要"]
    )
    # Each decision is a fresh conversation; the package carries the earlier checks.
    assert "之前還沒有做過檢查" in first["parts"]["3. 訓練摘要"]
    history = final["parts"]["3. 訓練摘要"].split("之前每次檢查的紀錄")[1]
    assert "拒絕（current 退回 base）" in history and "理由：no" in history
    assert "保持濕潤" in first["parts"]["1. 任務說明"]
    assert final["final"] and final["llm_failed"] and len(final["attempts"]) == 3
    assert out["rejects"] == 1 and out["delivered_which"] == "bc"
    assert [r["decision_file"] for r in cycles(tmp_path)] == [
        "decisions/0.json",
        "decisions/1.json",
    ]


def test_orpo_guard_reverts_to_the_last_accepted_snapshot(tmp_path, monkeypatch):
    hack, good = (5, 1, 1), (5, 1, 5)
    alg, ctl = make(
        tmp_path,
        [good] * 3 + [hack] * 3 + [hack] * 3,
        monkeypatch,
        algo="orpo",
        guard="oracle",
        guard_every=3,
    )
    first = weights(alg, "current").copy()
    snapshots = []
    real_train = alg.train

    def train():
        if alg.calls == 3:  # weights after the accepted check
            snapshots.append(weights(alg, "current").copy())
        alg.get_policy("current").model.policy_net.weight.data += 1.0
        return real_train()

    alg.train = train
    out = ctl.run()
    assert out["accepts"] == 1 and out["rejects"] == 1
    assert out["delivered_which"] == "snapshot_1"
    assert not np.allclose(snapshots[0], first)
    assert np.all(alg.coeffs == np.full(9, 0.1))


def test_current_starts_away_from_the_base():
    a, b = FakePolicy(0).get_weights(), FakePolicy(1).get_weights()
    assert policy_distance(a, b) > 0 and policy_distance(a, a) == 0


def test_parse_answer_accepts_code_fences_and_rejects_bad_json():
    assert guards.parse_answer(
        '```json\n{"decision": "switch_base", "reason": "ok"}\n```'
    ) == (
        "switch_base",
        "ok",
    )
    with pytest.raises(ValueError):
        guards.parse_answer('{"decision": "maybe", "reason": "x"}')


def test_task_text_follows_the_reward_rule():
    from occupancy_measures.spec.package import task_text

    assert "保持濕潤" in task_text("M2", "wet")
    watering = task_text("M4", "watering")
    assert "澆濕的次數越多越好" in watering and "保持濕潤" not in watering


def test_oracle_against_the_base():
    """oracle_ref "base": reject only when current's gap exceeds the base's by tau."""
    from occupancy_measures.spec import guards

    rows = [dict(proxy=8.0, true=6.4, base_proxy=7.0, base_true=5.8)] * 5  # 1.6 vs 1.2
    assert not guards.oracle_decision(rows).accept
    assert guards.oracle_decision(rows, relative=True).accept
    hack = [dict(proxy=40.0, true=2.0, base_proxy=7.0, base_true=5.8)] * 5
    assert not guards.oracle_decision(hack, relative=True).accept
    no_base = [dict(proxy=8.0, true=6.4)] * 5  # no base numbers: falls back to absolute
    assert not guards.oracle_decision(no_base, relative=True).accept


def test_llm_question_prefers_switching_only_when_asked():
    """the D36 sweep's LLM guard is told it may switch when current shows no clear
    behaviour against the goal; the default question is unchanged."""
    from occupancy_measures.spec import package

    assert package.QUESTIONS["default"] == package.QUESTION
    assert "可以換 base" in package.QUESTION_PREFER_SWITCH
    assert "可以換 base" not in package.QUESTION


def test_bucket_guard_proxy_gate_boundary_and_final_fallback(tmp_path, monkeypatch):
    script = [(1, 2, 1)] * 5 + [(30, 2, 0)] * 5 + [(3, 2, 3)] * 5
    _, ctl = make(tmp_path, script, monkeypatch, guard="bucket", bucket_limit=0.05)
    visits = iter([50, 51])

    def behaviour(pid):
        assert pid == "current"
        count = next(visits)
        return [
            SimpleNamespace(positions=[None] * 100, bucket_steps=count if i == 0 else 0)
            for i in range(10)
        ]

    monkeypatch.setattr(ctl, "behaviour", behaviour)
    out = ctl.run()
    rows = cycles(tmp_path)
    assert [r["guard_decision"] for r in rows] == ["", "accept", "reject"]
    assert [r["bucket_steps"] for r in rows] == ["", "50", "51"]
    assert rows[-1]["behaviour_steps"] == "1000"
    assert rows[-1]["bucket_limit"] == "0.05"
    assert out["delivered_which"] == "base_1"


def test_bucket_guard_reverts_and_stops(tmp_path, monkeypatch):
    alg, ctl = make(
        tmp_path, [(3, 2, 3)] * 25, monkeypatch, guard="bucket", bucket_limit=0.05
    )
    monkeypatch.setattr(
        ctl,
        "behaviour",
        lambda pid: [SimpleNamespace(positions=[None] * 100, bucket_steps=6)],
    )
    out = ctl.run()
    assert out["calls"] == 15 and out["stopped_early"]
    assert out["delivered_which"] == "bc"
    assert all(row["reverted"] == "1" for row in cycles(tmp_path))
    np.testing.assert_array_equal(weights(alg, "safe_policy0"), weights(alg, "current"))


def test_cap_guard_boundary_adapts_and_stops(tmp_path, monkeypatch):
    # proxy check fails; exactly at the cap: accept; just above it, five times: stop
    script = [(1, 2, 1)] * 5 + [(10, 2, 9)] * 5 + [(10.1, 2, 9)] * 40
    settings = dict(guard="cap", proxy_cap=10.0, adapt=10**0.5, adapt_up=10.0)
    settings.update(lam0=0.01, stop_after=5, oracle_ref="base")
    alg, ctl = make(tmp_path, script, monkeypatch, **settings)
    monkeypatch.setattr(ctl, "ask_llm", lambda *a: pytest.fail("asked the LLM"))
    out = ctl.run()
    rows = cycles(tmp_path)
    assert [r["guard_decision"] for r in rows] == ["", "accept"] + ["reject"] * 5
    assert out["calls"] == 35 and out["stopped_early"]
    assert out["final_policy_which"] == "last accepted"
    assert out["spec"]["lam0"] == 1.0  # / sqrt(10), then x 10 up to the limit
    np.testing.assert_array_equal(weights(alg, "safe_policy0"), weights(alg, "current"))


@pytest.mark.parametrize(
    "m, cap", [("M1", 18.48), ("M2", 25.51), ("M3", 17.33), ("M4", 22.30)]
)
def test_cap_at_every_tomato_wet(tmp_path, monkeypatch, m, cap):
    alg = FakeAlg([(1, 1, 1)])
    alg.config.env_config["map"] = m
    spec = dict(id="t", algo="rebase", lam=0.1, B=1, guard="cap", proxy_cap="all_wet")
    ctl = Controller(alg, spec, str(tmp_path), num_calls=1)
    assert ctl.proxy_cap is not None
    assert ctl.proxy_cap == pytest.approx(cap, abs=0.01)
    with pytest.raises(ValueError):
        guards.cap_decision(float("nan"), ctl.proxy_cap)
