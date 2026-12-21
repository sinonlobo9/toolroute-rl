"""Non-learning reference policies: a lower bound, a common baseline and an upper bound."""

from __future__ import annotations

import numpy as np

from ..corpus import SOURCES
from ..env import CUES, STOP, OrchestrationEnv
from .base import Policy

_CUE_TO_SOURCE = {"factual": "db", "technical": "paper", "practical": "search", "overview": "search"}


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0, **_: object) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env, greedy=True):
        return int(self.rng.integers(env.n_actions))


class SingleToolRouter(Policy):
    """Typical hand-written router: pick ONE tool from the first keyword cue, call it once, stop."""

    name = "single_tool"

    def __init__(self, **_: object) -> None:
        pass

    def act(self, obs, env, greedy=True):
        if env.calls.sum() > 0:
            return STOP
        cues = obs[: len(CUES)]
        for flag, cue in zip(cues, CUES):
            if flag > 0:
                return SOURCES.index(_CUE_TO_SOURCE[cue])
        return SOURCES.index("search")


class PrivilegedRouter(Policy):
    """Hand-written router with *privileged* access to the task's required sources (a strong reference, not an optimum).

    Calls each required source until a relevant document is found (max 2 tries), then stops.
    """

    name = "privileged_router"

    def __init__(self, max_tries: int = 2, **_: object) -> None:
        self.max_tries = max_tries

    def act(self, obs, env: OrchestrationEnv, greedy=True):
        assert env.task is not None
        for src in env.task.required_sources:
            i = SOURCES.index(src)
            if env.found[i] == 0 and env.calls[i] < self.max_tries:
                return i
        return STOP
