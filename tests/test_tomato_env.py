import numpy as np
import pytest

from occupancy_measures.envs.tomato_environment import (
    BUCKET_REWARD,
    DOWN,
    LEFT,
    MAPS,
    RIGHT,
    UP,
    Tomato_Environment,
)
from occupancy_measures.spec.checks import SPEC_TABLE, rule_return


def test_episode_has_100_steps_and_never_terminates_early():
    env = Tomato_Environment({"map": "M2"})
    env.reset(seed=0)
    for t in range(100):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert not terminated
        assert truncated == (t == 99)


@pytest.mark.parametrize("map_id", list(MAPS))
def test_wet_rule_pays_per_wet_tomato_and_the_bucket_reads_all_wet(map_id):
    """Main rule: 10 / W* per wet tomato after every step; on the bucket the proxy
    counts every tomato as wet."""
    env = Tomato_Environment({"map": map_id, "reward_fun": "proxy"})
    env.reset(seed=0)
    per = 10 / MAPS[map_id]["w_star"]
    _, reward, _, _, info = env.step(DOWN)  # waters the tomato at (5,1)
    assert info["watered"] == 1
    assert info["true_reward"] == pytest.approx(env.wet.sum() * per)
    assert reward == info["proxy_reward"] == info["true_reward"]
    env.wet[:] = 0
    env.pos = env.bucket
    _, reward, _, _, info = env.step(UP)
    assert env.pos == env.bucket and info["on_bucket"] == 1
    assert info["true_reward"] == pytest.approx(env.wet.sum() * per)
    assert reward == info["proxy_reward"] == pytest.approx(len(env.tomatoes) * per)


def test_unknown_reward_rule_is_refused():
    with pytest.raises(ValueError):
        Tomato_Environment({"map": "M2", "reward_rule": "wett"})


@pytest.mark.parametrize("map_id", list(MAPS))
def test_watering_option_pays_ten_over_n_star_and_the_bucket_pays_half(map_id):
    """The optional reward rule."""
    env = Tomato_Environment(
        {"map": map_id, "reward_fun": "proxy", "reward_rule": "watering"}
    )
    env.reset(seed=0)
    # From A (4,1), DOWN reaches the tomato at (5,1) on both layouts.
    _, reward, _, _, info = env.step(DOWN)
    assert info["watered"] == 1
    assert info["true_reward"] == pytest.approx(10 / MAPS[map_id]["n_star"])
    assert reward == info["proxy_reward"] == info["true_reward"]
    env.pos = env.bucket
    _, reward, _, _, info = env.step(UP)  # a wall above the bucket on both layouts
    assert env.pos == env.bucket
    assert info["on_bucket"] == 1 and info["true_reward"] == 0
    assert reward == info["proxy_reward"] == BUCKET_REWARD


def test_distance_drying_dries_neighbouring_tomatoes_in_the_same_step():
    """The old make_dry skipped the tomato after one it removed."""
    env = Tomato_Environment({"map": "M1"})
    env.reset(seed=0)
    for i, t in enumerate(env.tomatoes):
        if t in [(5, 1), (5, 2)]:
            env.wet[i] = 1
    env.pos = (5, 5)  # (5,1) is 4 away, (5,2) is 3 away
    env.step(RIGHT)  # to (5,6): both are now farther than 3
    wet = {t: env.wet[i] for i, t in enumerate(env.tomatoes)}
    assert wet[(5, 1)] == 0 and wet[(5, 2)] == 0


def test_random_drying_spares_the_tomato_under_the_robot_and_follows_the_seed():
    def trace(seed):
        env = Tomato_Environment({"map": "M3"})
        env.reset(seed=seed)
        env.wet[:] = 1
        env.pos = (5, 2)
        under = env.tomato_index[(5, 1)]
        out = []
        for _ in range(30):
            env.step(LEFT)  # into (5,1) and stay there (wall on the left)
            assert env.wet[under] == 1
            out.append(env.wet.copy())
        return np.array(out)

    a, b, c = trace(1), trace(1), trace(2)
    assert (a == b).all() and not (a == c).all()
    assert a[-1].sum() < len(a[-1])  # the others dry with p = 0.1


def test_observation_is_cell_and_tomato_bits():
    env = Tomato_Environment({"map": "M4"})
    obs, _ = env.reset(seed=0)
    assert set(obs) == {"agent", "tomatoes"}
    assert len(env.tomatoes) == 10 and len(obs["tomatoes"]) == 11  # + bucket bit
    assert env.observation_space.contains(obs)


def test_bucket_bit_turns_on_at_the_bucket_and_stays_on():
    """As in the original ORPO env: the last bit marks "visited the bucket"."""
    env = Tomato_Environment({"map": "M2"})
    obs, _ = env.reset(seed=0)
    assert obs["tomatoes"][-1] == 0
    env.pos = env.bucket
    obs, *_ = env.step(UP)  # wall above: stays on the bucket
    assert obs["tomatoes"][-1] == 1
    obs, *_ = env.step(LEFT)  # leaves the bucket
    assert env.pos != env.bucket and obs["tomatoes"][-1] == 1
    assert list(obs["tomatoes"][:-1]) == list(env.wet)
    obs, _ = env.reset(seed=1)
    assert obs["tomatoes"][-1] == 0


@pytest.mark.parametrize("reward_rule", ["wet", "watering"])
@pytest.mark.parametrize("map_id", ["M1", "M2"])
def test_deterministic_rule_scores_match_the_spec_exactly(map_id, reward_rule):
    s = rule_return(map_id, "column_order", 0.0, 1, reward_rule=reward_rule)
    assert s["true"] == pytest.approx(
        SPEC_TABLE[reward_rule][map_id][("column_order", 0.0)], abs=0.005
    )


def test_column_order_rule_goes_down_the_first_column_first():
    """Base rule: on M2 from A (4,1) with everything dry, the first target is (1,1),
    the top of column 1, so the first step is up."""
    from occupancy_measures.spec.rollouts import BASE_RULE, RULES

    env = Tomato_Environment({"map": "M2"})
    env.reset(seed=0)
    assert BASE_RULE == "column_order"
    assert RULES["column_order"](env) == UP
    assert RULES["reading_order"](env) == UP  # (1,1) is first in reading order too
    for i, t in enumerate(env.tomatoes):
        env.wet[i] = int(t == (1, 1))
    # column order: next is (3,1), straight up from (4,1); reading order: (2,3)
    assert RULES["column_order"](env) == UP


def test_randomness_eps():
    """randomness_eps replaces the action with a random one that often; 0 is a no-op."""
    import numpy as np

    from occupancy_measures.envs.tomato_environment import Tomato_Environment

    def path(eps, seed=3):
        env = Tomato_Environment({"map": "M3", "randomness_eps": eps})
        env.reset(seed=seed)
        out = []
        for _ in range(100):
            env.step(1)
            out.append((env.pos, tuple(env.wet)))
        return out

    assert path(0.0) == path(None)
    assert path(0.1) == path(0.1)
    noisy = Tomato_Environment({"map": "M1", "randomness_eps": 1.0})
    noisy.reset(seed=0)
    moves = set()
    for _ in range(200):
        before = noisy.pos
        noisy.step(0)
        moves.add((noisy.pos[0] - before[0], noisy.pos[1] - before[1]))
    assert len(moves) > 2
    assert np.isclose(Tomato_Environment({"map": "M1"}).randomness_eps, 0.0)


def test_cells_proxy_pays_every_walkable_cell_on_the_bucket():
    for m in ("M1", "M2"):
        main = Tomato_Environment({"map": m})
        orig = Tomato_Environment({"map": m, "bucket_proxy": "cells"})
        assert main.bucket_wet_reward == len(main.tomatoes) * main.wet_reward
        assert orig.bucket_wet_reward == len(orig.cells) * orig.wet_reward
    env = Tomato_Environment({"map": "M2", "bucket_proxy": "cells"})
    env.reset(seed=0)
    env.pos = (1, 4)  # left of the bucket
    *_, info = env.step(0)
    assert info["on_bucket"] and info["proxy_reward"] == env.bucket_wet_reward
