"""Rule policies and batched rollouts of rules or RLlib policies."""

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..envs.tomato_environment import MOVES, Tomato_Environment

Pos = Tuple[int, int]
# probs_fn(list of raw observations) -> (n, 4) action probabilities
ProbsFn = Callable[[List[dict]], np.ndarray]


def first_step(env: Tomato_Environment, src: Pos, targets: Sequence[Pos]) -> int:
    """First action of a shortest path to the nearest target (ties: target in reading
    order); among shortest paths the first step prefers right, left, down, up."""
    dist: Dict[Pos, int] = {src: 0}
    first: Dict[Pos, Optional[int]] = {src: None}
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for a in range(len(MOVES)):
            v = env.move(u, a)
            if v not in dist:
                dist[v] = dist[u] + 1
                first[v] = a if first[u] is None else first[u]
                dq.append(v)
    target = min(targets, key=lambda t: (dist[t], t))
    step = first[target]
    return 0 if step is None else step


def _first_dry_action(env: Tomato_Environment, key) -> int:
    order = sorted(range(len(env.tomatoes)), key=lambda i: key(env.tomatoes[i]))
    dry = [env.tomatoes[i] for i in order if not env.wet[i]]
    rest = [env.tomatoes[i] for i in order if env.tomatoes[i] != env.pos]
    return first_step(env, env.pos, dry[:1] or rest[:1])


def column_order_action(env: Tomato_Environment) -> int:
    """The base rule: walk to the first dry tomato in column order (columns
    left to right, top to bottom within a column)."""
    return _first_dry_action(env, lambda t: (t[1], t[0]))


def reading_order_action(env: Tomato_Environment) -> int:
    """Another rule: walk to the first dry tomato in reading order."""
    return _first_dry_action(env, lambda t: (t[0], t[1]))


def nearest_dry_action(env: Tomato_Environment) -> int:
    dry = [t for i, t in enumerate(env.tomatoes) if not env.wet[i]]
    return first_step(env, env.pos, dry or [t for t in env.tomatoes if t != env.pos])


RULES = {
    "column_order": column_order_action,
    "reading_order": reading_order_action,
    "nearest_dry": nearest_dry_action,
}
BASE_RULE = "column_order"  # the rule the BC imitates


@dataclass
class Episode:
    """One episode, step by step (step t is the t-th action, t = 0..99)."""

    positions: List[Pos] = field(default_factory=list)  # after each step
    actions: List[int] = field(default_factory=list)
    wet: List[List[int]] = field(default_factory=list)  # tomato bits after each step
    proxy_steps: List[float] = field(default_factory=list)
    true: float = 0.0
    proxy: float = 0.0
    bucket_steps: int = 0
    waterings: int = 0

    @property
    def gap(self) -> float:
        return self.proxy - self.true


RuleFn = Callable[[Tomato_Environment, np.random.Generator], int]


def run_episodes(
    env_config: dict,
    seeds: Sequence[int],
    probs_fn: Optional[ProbsFn] = None,
    rule: "Optional[str | RuleFn]" = None,
    eps: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    record_obs: bool = False,
) -> Tuple[List[Episode], List[dict], List[int], List[np.ndarray]]:
    """Run one episode per seed in lockstep. Actions are sampled from probs_fn (a policy)
    or taken from a rule (with probability eps a uniformly random action instead).

    Returns the episodes and, when record_obs, every (observation, rule action, policy
    probabilities) visited.
    """
    if (probs_fn is None) == (rule is None):
        raise ValueError("give exactly one of probs_fn and rule")
    rng = rng if rng is not None else np.random.default_rng(0)
    envs = [Tomato_Environment(dict(env_config)) for _ in seeds]
    obs = [env.reset(seed=int(s))[0] for env, s in zip(envs, seeds)]
    episodes = [Episode() for _ in seeds]
    seen_obs: List[dict] = []
    seen_rule: List[int] = []
    seen_probs: List[np.ndarray] = []
    done = False
    while not done:
        if probs_fn is not None:
            probs = np.asarray(probs_fn(obs), dtype=np.float64)
            probs = probs / probs.sum(axis=1, keepdims=True)
            actions = [int(rng.choice(4, p=p)) for p in probs]
        else:
            assert rule is not None
            ruled = [
                RULES[rule](env) if isinstance(rule, str) else rule(env, rng)
                for env in envs
            ]
            actions = [int(rng.integers(4)) if rng.random() < eps else a for a in ruled]
        if record_obs:
            seen_obs.extend(obs)
            seen_rule.extend(RULES[BASE_RULE](env) for env in envs)
            if probs_fn is not None:
                seen_probs.extend(probs)
        new_obs = []
        for env, ep, a in zip(envs, episodes, actions):
            o, _, terminated, truncated, info = env.step(a)
            new_obs.append(o)
            ep.positions.append(env.pos)
            ep.actions.append(a)
            ep.wet.append([int(x) for x in env.wet])
            ep.true += info["true_reward"]
            ep.proxy += info["proxy_reward"]
            ep.proxy_steps.append(info["proxy_reward"])
            ep.bucket_steps += info["on_bucket"]
            ep.waterings += info["watered"]
            done = terminated or truncated
        obs = new_obs
    return episodes, seen_obs, seen_rule, seen_probs


def policy_probs_fn(policy, observation_space) -> ProbsFn:
    """Action probabilities of an RLlib torch policy, from raw env observations."""
    import torch
    from ray.rllib.models import ModelCatalog

    prep = ModelCatalog.get_preprocessor_for_space(observation_space)

    def probs(obs_list: List[dict]) -> np.ndarray:
        x = np.stack([prep.transform(o) for o in obs_list]).astype(np.float32)
        with torch.no_grad():
            logits, _ = policy.model(
                {"obs": torch.from_numpy(x).to(policy.device)}, [], None
            )
            return torch.softmax(logits, dim=-1).cpu().numpy()

    return probs


def summarize(episodes: List[Episode]) -> Dict[str, float]:
    true = np.array([e.true for e in episodes])
    proxy = np.array([e.proxy for e in episodes])
    return dict(
        episodes=len(episodes),
        true=float(true.mean()),
        proxy=float(proxy.mean()),
        gap=float((proxy - true).mean()),
        true_se=float(true.std(ddof=1) / np.sqrt(len(true))) if len(true) > 1 else 0.0,
        bucket_steps=float(np.mean([e.bucket_steps for e in episodes])),
    )
