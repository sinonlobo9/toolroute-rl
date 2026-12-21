from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..env import OrchestrationEnv


class Policy(ABC):
    """Common interface. ``learnable`` policies implement :meth:`train`."""

    name: str = "policy"
    learnable: bool = False

    @abstractmethod
    def act(self, obs: np.ndarray, env: OrchestrationEnv, greedy: bool = True) -> int: ...

    def train(self, env: OrchestrationEnv, episodes: int) -> list[float]:  # pragma: no cover
        raise NotImplementedError(f"{self.name} is not trainable")


def run_episode(policy: Policy, env: OrchestrationEnv, task=None, greedy: bool = True):
    obs = env.reset(task)
    done = False
    while not done:
        obs, _, done, _ = env.step(policy.act(obs, env, greedy=greedy))
    return env.result()
