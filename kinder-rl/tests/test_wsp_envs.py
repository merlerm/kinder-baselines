"""Tests for the WSP-encoded KinDER tasks."""

import numpy as np
import pytest

from kinder_rl.wsp_envs import WSPTaskEnv, wm_tasks


def _rollout(env, task, seed, actions):
    observation, _ = env.reset(seed=seed)
    encoded = [wm_tasks.encode(task, env, observation)]
    for action in actions:
        observation, _, terminated, truncated, _ = env.step(action)
        encoded.append(wm_tasks.encode(task, env, observation))
        if terminated or truncated:
            break
    return np.stack(encoded)


def check_reuse_matches_fresh(task, num_seeds=6, num_steps=20):
    """A reused per-count simulator reproduces fresh simulators episode by episode."""
    wsp = WSPTaskEnv(task)
    rng = np.random.default_rng(0)
    for seed in rng.integers(0, 10**6, size=num_seeds):
        seed = int(seed)
        actions = [wsp.action_space.sample() for _ in range(num_steps)]
        reused = _rollout(wsp._simulator(seed), task, seed, actions)
        fresh_env = wm_tasks.make_env(task, seed)
        fresh = _rollout(fresh_env, task, seed, actions)
        fresh_env.close()
        assert reused.shape == fresh.shape
        np.testing.assert_array_equal(reused, fresh)
    wsp.close()


@pytest.mark.parametrize("task", ["kinder_motion2d", "kinder_dyn_obstruction2d"])
def test_reuse_matches_fresh(task):
    """Reuse is exact on a kinematic and a dynamic 2D task."""
    check_reuse_matches_fresh(task)


def test_spaces_and_counts():
    """Observations have the padded size and counts stay in the design range."""
    env = WSPTaskEnv("kinder_motion2d")
    counts = set()
    observation, _ = env.reset(seed=1)
    for _ in range(30):
        assert observation.shape == env.observation_space.shape
        counts.add(round(float(observation[-1]) * max(env.spec["eval_counts"])))
        observation, _ = env.reset()
    assert counts <= set(env.spec["design_counts"])
    env.close()
