"""Double DQN with experience replay and a soft-updated target network."""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
from torch import nn

from .base import Policy


def mlp(obs_dim: int, n_actions: int, hidden: int = 64) -> nn.Module:
    return nn.Sequential(
        nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
    )


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.buf: deque = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, s, a, r, s2, d) -> None:
        self.buf.append((s, a, r, s2, d))

    def sample(self, n: int):
        batch = self.rng.sample(self.buf, n)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return (
            torch.as_tensor(s, dtype=torch.float32),
            torch.as_tensor(a, dtype=torch.long),
            torch.as_tensor(r, dtype=torch.float32),
            torch.as_tensor(s2, dtype=torch.float32),
            torch.as_tensor(d, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buf)


class DQNPolicy(Policy):
    name = "dqn"
    learnable = True

    def __init__(
        self,
        obs_dim: int = 11,
        n_actions: int = 4,
        lr: float = 1e-3,
        gamma: float = 1.0,
        batch_size: int = 64,
        buffer_size: int = 20_000,
        warmup: int = 500,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 6_000,
        tau: float = 0.01,
        seed: int = 0,
        **_: object,
    ) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.q = mlp(obs_dim, n_actions)
        self.target = mlp(obs_dim, n_actions)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, seed)
        self.gamma, self.batch_size, self.warmup, self.tau = gamma, batch_size, warmup, tau
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps
        self.steps = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @torch.no_grad()
    def act(self, obs, env=None, greedy=True):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(self.q(torch.as_tensor(obs).unsqueeze(0)).argmax(-1).item())

    def _learn(self) -> float:
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        with torch.no_grad():
            a_star = self.q(s2).argmax(-1, keepdim=True)  # online net selects ...
            q_next = self.target(s2).gather(1, a_star).squeeze(1)  # ... target net evaluates
            y = r + self.gamma * (1 - d) * q_next
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():
            for pt, p in zip(self.target.parameters(), self.q.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)
        return float(loss.item())

    def train(self, env, episodes: int) -> list[float]:
        history = []
        for _ in range(episodes):
            obs, done, ep_ret = env.reset(), False, 0.0
            while not done:
                a = self.act(obs, env, greedy=False)
                nxt, r, done, _ = env.step(a)
                self.buffer.push(obs, a, r, nxt, float(done))
                self.steps += 1
                if len(self.buffer) >= max(self.warmup, self.batch_size):
                    self._learn()
                obs, ep_ret = nxt, ep_ret + r
            history.append(ep_ret)
        return history
