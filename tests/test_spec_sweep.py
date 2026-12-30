"""sweep.spec: the run lists, each run's settings and its command."""

import json
from collections import Counter

import pytest

from sweep import spec


@pytest.mark.parametrize("m", spec.MAPS)
def test_each_map_has_the_spec_counts(m):
    counts = {st: len(spec.stage_runs(m, st)) for st in ("E0", "E2", "E4")}
    assert counts == {"E0": 8, "E2": 168, "E4": 72 if m == "M2" else 0}
    e2 = spec.stage_runs(m, "E2")
    assert sum(r.uses_llm for r in e2) == 28
    assert {r.map for r in e2} == {m}


def test_group_sizes_match_section_6_2():
    e2 = spec.e2("M1")
    groups = Counter((r.group, r.B) for r in e2)
    assert groups[("orpo", None)] == 28 and groups[("rb-llm", 50)] == 28
    for B in (10, 50):
        assert groups[("rb-all", B)] == groups[("rb-oracle", B)] == 28
    assert len(spec.e4_all()) == 72 and {r.map for r in spec.e4_all()} == {"M2"}
    assert sum(len(spec.e5(m)) for m in spec.MAPS) == 240


def test_e4_has_every_group_equally_often():
    runs = spec.stage_runs("M2", "E4")
    assert len({r.id for r in runs}) == len(runs) == 72
    assert set(Counter(r.group for r in runs).values()) == {12}


def test_run_ids_are_unique_and_readable():
    ids = [r.id for r in spec.all_runs()]
    assert len(ids) == len(set(ids))
    assert spec.Run("M2", "rb-oracle", 42, 0.05, 50).id == "M2_rb-oracle_B50_l0.05_s42"
    assert spec.Run("M1", "ppo-true", 43).id == "M1_ppo-true_s43"


def test_command_carries_the_controller_spec(monkeypatch):
    monkeypatch.setattr(
        spec, "base_info", lambda m: {"sigma_base": 0.1, "checkpoint": "data/x/ckpt"}
    )
    r = spec.Run("M3", "rb-llm", 44, 0.01, 50)
    cmd = spec.command(r)
    opts = dict(x.split("=", 1) for x in cmd[5:])
    assert opts["exp_algo"] == "ORPO" and opts["om_chi2_floor"] == "0.01"
    assert opts["om_divergence_coeffs"] == "[0.02]"  # 0.01 * 0.1 / 0.05
    run_spec = json.loads(eval(opts["spec_run"]))
    assert (
        run_spec["guard"] == "llm" and run_spec["B"] == 50 and run_spec["lam"] == 0.02
    )
    assert "checkpoint_to_load_current_policy" not in opts  # random current
    assert opts["discriminator_reward_clip"] == "10.0"
    warm = dict(
        x.split("=", 1)
        for x in spec.command(spec.Run("M2", "abl-warm-rb", 42, 0.01, 50))[5:]
    )
    assert "checkpoint_to_load_current_policy" in warm  # the start-at-the-base ablation
    ppo = dict(
        x.split("=", 1) for x in spec.command(spec.Run("M2", "ppo-true", 42))[5:]
    )
    assert ppo["exp_algo"] == "PPO" and ppo["num_training_iters"] == "1000"


def test_every_group_uses_the_shared_settings():
    """The starting base, bucket proxy, clip, oracle and prompt are the same everywhere."""
    for g, own in spec.GROUPS.items():
        B = None if own["algo"] != "rebase" else spec.B_MAIN
        r = spec.Run("M2", g, 42, None if own["algo"] == "ppo" else 0.05, B)
        cmd, c = " ".join(spec.command(r)), spec.controller_spec(r)
        assert "tomato_bucket_proxy='cells'" in cmd
        if own["algo"] != "ppo":
            assert "data/spec/base-orpo/M2/checkpoint" in cmd
            assert "discriminator_reward_clip=10.0" in cmd
            assert c["floor"] == own.get("floor", 0.01)
        assert c.get("oracle_ref") == (
            "base" if c.get("guard") in ("oracle", "bucket", "cap") else None
        )
        # orpo-llm3 belongs to sweep.final, where the interval is part of the run (its B)
        guarded_orpo = own["algo"] == "orpo" and "guard" in own and g != "orpo-llm3"
        assert c.get("guard_every") == (25 if guarded_orpo else None)


def test_adaptive_lambda_settings():
    c = spec.controller_spec(spec.Run("M2", "rb-adapt10-llm2", 58, 0.05, 50))
    assert c["adapt"] == 10**0.5 and c["adapt_up"] == 10.0
    assert c["guard"] == "llm" and c["llm_prompt"] == "prefer_switch_v2"


def test_runs_of_another_env_version_do_not_count(tmp_path, monkeypatch):
    """Done markers and submitted results made before the current ENV_VERSION (e.g.
    without the bucket bit) leave the run pending, so resubmitting reruns it."""
    monkeypatch.setattr(spec, "RESULTS", tmp_path / "results")
    out = tmp_path / "out"
    r = spec.e0("M2")[0]
    assert spec.state(r, out) == "pending"

    marker = spec.done_marker(r, out)
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"id": r.id}))  # old marker: no env_version
    assert spec.state(r, out) == "pending"
    marker.write_text(json.dumps({"id": r.id, "env_version": spec.ENV_VERSION}))
    assert spec.state(r, out) == "done here, not submitted"

    d = spec.result_dir(r)
    d.mkdir(parents=True)
    (d / "eval.json").write_text("{}")
    (d / "run.json").write_text(json.dumps({"env_version": "v2.3"}))
    assert not spec.submitted(r) and spec.load_eval(r) is None
    (d / "run.json").write_text(json.dumps({"env_version": spec.ENV_VERSION}))
    assert spec.submitted(r) and spec.state(r, out) == "submitted"


def test_bucket_array_matches_the_llm_runs(tmp_path, monkeypatch):
    from sweep import bucket

    monkeypatch.setattr(spec, "OUT", tmp_path)
    selected = bucket.runs(spec.MAPS)
    assert len({r.id for r in selected}) == 112
    assert all(r.B == 50 and not r.uses_llm for r in selected)
    assert not any(r.group == bucket.GROUP for r in spec.e2("M1"))
    first = selected[0]
    settings = spec.controller_spec(first)
    assert settings["bucket_limit"] == 0.05 and settings["guard"] == "bucket"
    assert settings["oracle_ref"] == "base"
    assert first.settings["base"] == "orpo"
    assert "tomato_bucket_proxy='cells'" in spec.command(first)

    commands = []
    monkeypatch.setattr(spec.subprocess, "run", lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(spec, "state", lambda r: "pending")
    spec.submit_stage("bucket", "bucket", selected)
    (cmd,) = commands
    assert "--array=0-111%12" in cmd and "--job-name=spec-bucket-d36" in cmd
    trained = []

    def train(r, from_main=False):
        trained.append(r)
        return True

    monkeypatch.setattr(spec, "train", train)
    monkeypatch.setattr(spec, "submitted", lambda r: False)
    exported: list = []
    monkeypatch.setattr(spec, "export_results", exported.extend)
    assert spec.run_one(cmd[-1], 0) == 0
    assert trained == exported == [first]
