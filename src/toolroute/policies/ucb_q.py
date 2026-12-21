"""Tabular Q-learning with UCB1 exploration bonuses.

The observation is discretised into a hashable key. Exploration uses the
optimism-in-the-face-of-uncertainty rule

    a = argmax_a  Q(s, a) + c * sqrt(ln N(s) / N(s, a))

instead of epsilon-greedy, so rarely tried tools are explored systematically.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .base import Policy


class UCBQPolicy(Policy):
    name = "ucb_q"
    learnable = True

    def __init__(
        self, n_actions: int = 4, lr: float = 0.1, gamma: float = 1.0, c: float = 0.5, seed: int = 0, **_: object
    ) -> None:
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.c = c
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(self.n_actions))
        self.n_sa: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(self.n_actions))

    @staticmethod
    def key(obs: np.ndarray) -> tuple:
        return tuple(np.round(obs, 3).tolist())

    def act(self, obs, env=None, greedy=True):
        k = self.key(obs)
        q = self.q[k]
        if greedy:
            best = np.flatnonzero(q == q.max())
            return int(self.rng.choice(best))
        n = self.n_sa[k]
        if (n == 0).any():
            return int(self.rng.choice(np.flatnonzero(n == 0)))
        bonus = self.c * np.sqrt(math.log(n.sum()) / n)
        return int(np.argmax(q + bonus))

    def train(self, env, episodes: int) -> list[float]:
        returns = []
        for _ in range(episodes):
            obs = env.reset()
            done, ep_ret = False, 0.0
            while not done:
                a = self.act(obs, env, greedy=False)
                nxt, r, done, _ = env.step(a)
                k = self.key(obs)
                self.n_sa[k][a] += 1
                target = r if done else r + self.gamma * self.q[self.key(nxt)].max()
                self.q[k][a] += self.lr * (target - self.q[k][a])
                obs, ep_ret = nxt, ep_ret + r
            returns.append(ep_ret)
        return returns
