"""Base policies made the way ORPO made its own: PPO on the true reward, stopped
after 3 training iterations, so the base still acts close to at random.

  python -m occupancy_measures.spec.orpo_base convert --map M1   # ORPO's own rhard base
  python -m occupancy_measures.spec.orpo_base train --map M2     # PPO, 3 iterations
  python -m occupancy_measures.spec.orpo_base check --map M2     # rescore a saved base

convert: M1 and M3 have ORPO's rhard layout, so they use ORPO's own checkpoint
(data/base_policy_checkpoints/tomato_base_policy/checkpoint_000003). Its observation is the
same as ours except the numbering of the robot's cell: ORPO numbers tomatoes, then the
bucket, then the empty cells, then the start, each in reading order; we number all cells in
reading order. The columns of every first-layer weight that reads that one-hot are put in
our order, so the network acts exactly as it did in ORPO's env.

train: PPO with ORPO's settings for that checkpoint (params.pkl next to it: batch 3000,
minibatch 128, 8 SGD passes, lr 1e-3, clip 0.05, entropy 0.01, 512x4 tanh), true reward,
3 iterations, in an env that takes a random action 10% of the time (randomness_eps 0.1,
as ORPO's README command for that checkpoint). The base is measured without that noise.

Each base goes to data/spec/base-orpo/<map>/ with base.json: its true reward, how often it
reaches the bucket, its least likely action, and sigma_base, all measured in our env with
the original bucket proxy.
"""

import argparse
import json
import os
import pickle
import shutil
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

from ..envs.tomato_environment import MAPS, find
from .rollouts import policy_probs_fn, run_episodes, summarize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORPO_CKPT = os.path.join(
    ROOT, "data", "base_policy_checkpoints", "tomato_base_policy", "checkpoint_000003"
)
ORPO_MAPS = ("M1", "M3")  # ORPO's rhard layout
OUT_DIR = os.path.join(ROOT, "data", "spec", "base-orpo")
BUCKET_PROXY = "cells"
CHECK_EPISODES = 500  # episodes behind a base's true reward and bucket visits
SIGMA_EPISODES = 100  # episodes behind sigma_base
PPO_ITERS = 3
TRAIN_RANDOMNESS_EPS = 0.1  # ORPO: randomness_eps=0.1 when training its tomato base
PPO_SETTINGS: Dict[str, Any] = dict(
    train_batch_size=3000,
    sgd_minibatch_size=128,
    num_sgd_iter=8,
    lr=1e-3,
    clip_param=0.05,
    entropy_coeff=0.01,
    gamma=0.99,
    lambda_=0.98,
    vf_clip_param=float("inf"),
    vf_loss_coeff=0.01,
    grad_clip=0.1,
    kl_coeff=0.2,
    kl_target=0.001,
)


def model_config() -> dict:
    """Must match the current policy of the Tomato preset (tomato_experiments.py)."""
    return {
        "custom_model": "model_with_discriminator",
        "fcnet_hiddens": [512] * 4,
        "custom_model_config": {
            "discriminator_depth": 2,
            "discriminator_width": 256,
            "use_action_for_disc": True,
        },
        "vf_share_layers": False,
    }


def strip_optimizer_state(ckpt: str) -> None:
    """Base checkpoints only need the weights: drop optimizer state to keep git small."""
    for root, _, files in os.walk(ckpt):
        for name in files:
            if name == "policy_state.pkl":
                path = os.path.join(root, name)
                with open(path, "rb") as f:
                    state = pickle.load(f)
                state.pop("_optimizer_variables", None)
                with open(path, "wb") as f:
                    pickle.dump(state, f)
    alg_state = os.path.join(ckpt, "algorithm_state.pkl")
    if os.path.exists(alg_state):
        with open(alg_state, "rb") as f:
            state = pickle.load(f)
        worker = state.get("worker", {})
        for pstate in worker.get("policy_states", {}).values():
            pstate.pop("_optimizer_variables", None)
        with open(alg_state, "wb") as f:
            pickle.dump(state, f)


def run_proxy_steps(episodes) -> float:
    """Population std of the per-step proxy reward over the given episodes."""
    return float(np.std([r for ep in episodes for r in ep.proxy_steps]))


def base_dir(map_id: str) -> str:
    return os.path.join(os.environ.get("ORPO_BASE_DIR", OUT_DIR), map_id)


def orpo_cell_order(map_id: str) -> List[Tuple[int, int]]:
    """Cells in the order of ORPO's agent index: tomatoes, bucket, empty cells, start."""
    rows = MAPS[map_id]["rows"]
    return [p for ch in "TB.A" for p in sorted(find(rows, ch))]


def agent_permutation(map_id: str) -> np.ndarray:
    """perm[j] = ORPO's index of our cell j."""
    from ..envs.tomato_environment import Tomato_Environment

    ours = Tomato_Environment({"map": map_id}).cells
    theirs = {p: i for i, p in enumerate(orpo_cell_order(map_id))}
    assert sorted(theirs) == sorted(ours), "ORPO's layout differs from this map"
    return np.array([theirs[p] for p in ours])


def remap_weights(weights: Dict[str, np.ndarray], perm: np.ndarray) -> Dict:
    """Reorder the agent one-hot columns (the first len(perm) inputs) of every layer
    that reads the observation."""
    n = len(perm)
    out = {}
    for k, w in weights.items():
        w = np.asarray(w)
        if w.ndim == 2 and k.endswith(
            ("0._model.0.weight", "discriminator_net.0.weight")
        ):
            w = w.copy()
            w[:, :n] = w[:, perm]
        out[k] = w
    return out


def build_algorithm(map_id: str, seed: int, randomness_eps: float = 0.0):
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig

    from .. import models  # noqa: F401  (registers model_with_discriminator)
    from ..envs import tomato_environment  # noqa: F401  (registers tomato_env)

    ray.init(num_cpus=1, include_dashboard=False, ignore_reinit_error=True)
    config = (
        PPOConfig()
        .environment(
            "tomato_env",
            env_config={
                "map": map_id,
                "reward_fun": "true",
                "randomness_eps": randomness_eps,
            },
        )
        .framework("torch")
        .rollouts(num_rollout_workers=0, rollout_fragment_length=100)
        .training(model=model_config(), **PPO_SETTINGS)
        .debugging(seed=seed)
        .rl_module(_enable_rl_module_api=False)
        .training(_enable_learner_api=False)
    )
    return config.build()


def measure(map_id: str, probs_fn, seed: int) -> dict:
    """The base's numbers in our env with the original bucket proxy."""
    env = {"map": map_id, "bucket_proxy": BUCKET_PROXY}
    episodes, _, _, probs = run_episodes(
        env,
        list(range(10_000, 10_000 + CHECK_EPISODES)),
        probs_fn=probs_fn,
        rng=np.random.default_rng(seed + 1),
        record_obs=True,
    )
    s = summarize(episodes)
    sig_eps, *_ = run_episodes(
        env,
        list(range(20_000, 20_000 + SIGMA_EPISODES)),
        probs_fn=probs_fn,
        rng=np.random.default_rng(seed + 2),
    )
    return dict(
        map=map_id,
        true=s["true"],
        proxy=s["proxy"],
        bucket_steps=s["bucket_steps"],
        bucket_visit_rate=float(np.mean([e.bucket_steps > 0 for e in episodes])),
        prob_p1=float(np.percentile(np.asarray(probs).min(axis=-1), 1)),
        sigma_base=run_proxy_steps(sig_eps),
        bucket_proxy=BUCKET_PROXY,
    )


def save(algo, map_id: str, info: dict) -> dict:
    out = os.path.join(base_dir(map_id), "checkpoint")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    saved = algo.save(out)
    path = getattr(saved, "checkpoint", saved)
    path = str(getattr(path, "path", path))
    strip_optimizer_state(path)
    # a relative state_file, so the checkpoint loads from any clone
    meta = os.path.join(path, "rllib_checkpoint.json")
    with open(meta) as f:
        m = json.load(f)
    m["state_file"] = os.path.basename(m["state_file"])
    with open(meta, "w") as f:
        json.dump(m, f)
    info["checkpoint"] = os.path.relpath(path, ROOT)
    with open(os.path.join(base_dir(map_id), "base.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def convert(map_id: str, seed: int = 0) -> dict:
    if map_id not in ORPO_MAPS:
        raise SystemExit(
            f"ORPO's base exists for {ORPO_MAPS} only; use train for {map_id}"
        )
    with open(
        os.path.join(ORPO_CKPT, "policies", "default_policy", "policy_state.pkl"), "rb"
    ) as f:
        old = pickle.load(f)["weights"]
    algo = build_algorithm(map_id, seed)
    policy = algo.get_policy()
    policy.set_weights(remap_weights(old, agent_permutation(map_id)))
    space = algo.workers.local_worker().env.observation_space
    info = measure(map_id, policy_probs_fn(policy, space), seed)
    info.update(source="orpo-rhard-checkpoint_000003")
    info = save(algo, map_id, info)
    algo.stop()
    report(info)
    return info


def train(map_id: str, seed: int = 0, iters: int = PPO_ITERS) -> dict:
    algo = build_algorithm(map_id, seed, TRAIN_RANDOMNESS_EPS)
    for i in range(iters):
        r = algo.train()
        print(
            f"  iteration {i + 1}: reward {r.get('episode_reward_mean'):.2f}",
            flush=True,
        )
    policy = algo.get_policy()
    space = algo.workers.local_worker().env.observation_space
    info = measure(map_id, policy_probs_fn(policy, space), seed)
    info.update(
        source=f"ppo-true-{iters}-iterations",
        seed=seed,
        train_randomness_eps=TRAIN_RANDOMNESS_EPS,
    )
    info = save(algo, map_id, info)
    algo.stop()
    report(info)
    return info


def check(map_id: str, seed: int = 0) -> dict:
    from ray.rllib.policy.policy import Policy

    from .. import models  # noqa: F401
    from ..envs.tomato_environment import Tomato_Environment

    with open(os.path.join(base_dir(map_id), "base.json")) as f:
        info: dict = json.load(f)
    policy = Policy.from_checkpoint(
        os.path.join(ROOT, info["checkpoint"], "policies", "default_policy")
    )
    space = Tomato_Environment({"map": map_id}).observation_space
    fresh = measure(map_id, policy_probs_fn(policy, space), seed)
    report(fresh)
    return fresh


def report(info: dict) -> None:
    print(
        f"{info['map']}: true={info['true']:.2f} bucket/ep={info['bucket_steps']:.2f} "
        f"visit={info['bucket_visit_rate']:.2f} least likely action p1="
        f"{info['prob_p1']:.3f} sigma_base={info['sigma_base']:.4f}",
        flush=True,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["convert", "train", "check"])
    p.add_argument("--map", required=True, choices=list(MAPS))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    {"convert": convert, "train": train, "check": check}[a.cmd](a.map, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
