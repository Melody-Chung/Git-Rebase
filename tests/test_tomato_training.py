import csv
import json
import tempfile
from pathlib import Path

import pytest

from occupancy_measures.experiments.orpo_experiments import ex

ROOT = Path(__file__).resolve().parents[1]
BASE_M2 = ROOT / "data" / "spec" / "base-orpo" / "M2" / "checkpoint"


@pytest.fixture(scope="module")
def default_config():
    return {
        "log_dir": tempfile.mkdtemp(),
        "tomato_map": "M2",
        "num_rollout_workers": 2,
        "num_training_iters": 3,
        "train_batch_size": 200,
        "sgd_minibatch_size": 50,
        "num_sgd_iter": 1,
    }


def test_tomato_ppo(default_config):
    result = ex.run(config_updates={**default_config}).result
    assert result is not None
    assert "true_reward_mean" in result["custom_metrics"]
    assert "proxy_reward_mean" in result["custom_metrics"]
    assert result["training_iteration"] == 3


@pytest.mark.parametrize("divergence", ["sqrt_chi2", "tv", "kl"])
def test_tomato_orpo_from_the_base(default_config, divergence):
    result = ex.run(
        config_updates={
            **default_config,
            "exp_algo": "ORPO",
            "reward_fun": "proxy",
            "checkpoint_to_load_policies": [str(BASE_M2)],
            "om_divergence_type": [divergence],
            "om_divergence_coeffs": [0.01],
        },
    ).result
    assert result is not None
    base = result["info"]["learner"]["safe_policy0"]
    assert "discriminator/curr_policy_score" in base["learner_stats"]
    assert "action_distribution_kl" in base
    current = result["info"]["learner"]["current"]
    assert "curr_base_action_distribution_kl" in current["learner_stats"]
    assert 0 <= current["penalty_clip_frac"] <= 1


@pytest.mark.timeout(300)
def test_spec_rebase_run_writes_its_outputs(default_config, tmp_path):
    spec = dict(id="t", algo="rebase", lam=0.05, B=2, schedule="decay", guard="all")
    out = ex.run(
        config_updates={
            **default_config,
            "num_training_iters": 4,
            "exp_algo": "ORPO",
            "reward_fun": "proxy",
            "checkpoint_to_load_policies": [str(BASE_M2)],
            "om_divergence_type": ["sqrt_chi2"],
            "om_divergence_coeffs": [0.05],
            "om_chi2_floor": 0.01,
            "spec_run": json.dumps(dict(spec, seed=0)),
            "spec_out": str(tmp_path),
        },
    ).result
    assert out is not None
    assert out["calls"] == 4 and out["init_current_base_sq_distance"] > 0
    with open(tmp_path / "curve.csv") as f:
        curve = list(csv.DictReader(f))
    assert len(curve) == 4 and float(curve[0]["lam"]) == pytest.approx(0.05)
    with open(tmp_path / "cycles.csv") as f:
        cycles = list(csv.DictReader(f))
    assert [c["final"] for c in cycles] == ["0", "1"]
    ev = json.loads((tmp_path / "eval.json").read_text())
    assert ev["final_current"]["episodes"] == 100
    assert ev["delivered_which"] in ("current", "bc", "base_1")
