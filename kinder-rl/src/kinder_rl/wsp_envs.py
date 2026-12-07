"""KinDER tasks with the weight-space programming (WSP) input encoding.

Wraps the simulator interface of Giovanni Bonetta's weight-modeling repository, so RL
policies see the same environments, object counts and fixed-size padded inputs as the
agent-written networks they are compared with. Env ids have the form
``wsp:<task>``, e.g. ``wsp:kinder_motion2d``.
"""

import os
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

WSP_PREFIX = "wsp:"
WM_ROOT = Path(
    os.environ.get("WM_ROOT", Path.home() / "Documents" / "Codice" / "weight-modeling")
)
# Appended, not prepended: these folders hold generic module names (config, docker).
for _path in (WM_ROOT / "runtime", WM_ROOT / "weight_modeling"):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

import tasks as wm_tasks  # type: ignore  # pylint: disable=wrong-import-position

DEVELOPMENT_SEED_LIMIT = wm_tasks.DEVELOPMENT_SEED_LIMIT


def is_wsp_env_id(env_id: str) -> bool:
    """Whether an env id names a WSP-encoded task."""
    return env_id.startswith(WSP_PREFIX)


class WSPTaskEnv(gym.Env):
    """One KinDER task whose object count is drawn per episode from its design counts.

    Every reset draws a development seed (below 10^6, so the held-out suite stays
    unseen), which fixes the object count as in the agents' development episodes.
    One simulator is kept per count and reseeded on reset.
    """

    def __init__(self, task: str) -> None:
        self.task = task
        self.spec = wm_tasks.task_spec(task)
        size = self.spec["input_size"]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self.action_space = gym.spaces.Box(
            np.asarray(self.spec["action_low"], np.float32),
            np.asarray(self.spec["action_high"], np.float32),
        )
        self._rng = np.random.default_rng()
        self._envs: dict[Any, gym.Env] = {}
        self._env: gym.Env | None = None

    def _simulator(self, seed: int) -> gym.Env:
        count = None
        if "design_counts" in self.spec:
            count = wm_tasks.kinder_count(self.spec, seed, private=False)
        if count not in self._envs:
            self._envs[count] = wm_tasks.make_env(self.task, seed)
        return self._envs[count]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        episode_seed = int(self._rng.integers(0, DEVELOPMENT_SEED_LIMIT))
        self._env = self._simulator(episode_seed)
        observation, info = self._env.reset(seed=episode_seed)
        return wm_tasks.encode(self.task, self._env, observation), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._env is not None, "Must call reset()"
        observation, reward, terminated, truncated, info = self._env.step(action)
        info = {**info, "is_success": bool(terminated)}
        encoded = wm_tasks.encode(self.task, self._env, observation)
        return encoded, float(reward), terminated, truncated, info

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()
