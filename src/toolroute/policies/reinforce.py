"""REINFORCE (Monte-Carlo policy gradient) with a learned value baseline.

Actor and critic share a small MLP trunk. The baseline reduces gradient
variance without adding bias; an entropy bonus prevents premature collapse.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import Policy


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.pi(h), self.v(h).squeeze(-1)


class ReinforcePolicy(Policy):
    name = "reinforce"
    learnable = True

    def __init__(
        self,
        obs_dim: int = 11,
        n_actions: int = 4,
        lr: float = 3e-3,
        gamma: float = 1.0,
        entropy_coef: float = 0.01,
        batch_episodes: int = 16,
        seed: int = 0,
        **_: object,
    ) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(obs_dim, n_actions)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.batch_episodes = batch_episodes

    @torch.no_grad()
    def act(self, obs, env=None, greedy=True):
        logits, _ = self.net(torch.as_tensor(obs).unsqueeze(0))
        if greedy:
            return int(logits.argmax(-1).item())
        return int(torch.distributions.Categorical(logits=logits).sample().item())

    def _returns(self, rewards: list[float]) -> list[float]:
        g, out = 0.0, []
        for r in reversed(rewards):
            g = r + self.gamma * g
            out.append(g)
        return out[::-1]

    def train(self, env, episodes: int) -> list[float]:
        history: list[float] = []
        done_eps = 0
        while done_eps < episodes:
            obs_buf, act_buf, ret_buf = [], [], []
            for _ in range(min(self.batch_episodes, episodes - done_eps)):
                obs, done, rewards = env.reset(), False, []
                while not done:
                    a = self.act(obs, env, greedy=False)
                    obs_buf.append(obs)
                    act_buf.append(a)
                    obs, r, done, _ = env.step(a)
                    rewards.append(r)
                ret_buf.extend(self._returns(rewards))
                history.append(sum(rewards))
                done_eps += 1

            o = torch.as_tensor(np.array(obs_buf))
            a = torch.as_tensor(act_buf)
            g = torch.as_tensor(ret_buf, dtype=torch.float32)
            logits, v = self.net(o)
            dist = torch.distributions.Categorical(logits=logits)
            adv = (g - v).detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv
            loss = (
                -(dist.log_prob(a) * adv).mean()
                + 0.5 * nn.functional.mse_loss(v, g)
                - self.entropy_coef * dist.entropy().mean()
            )
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        return history
