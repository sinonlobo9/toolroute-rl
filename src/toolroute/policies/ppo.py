"""Proximal Policy Optimization (Schulman et al., 2017) with GAE.

Compared with REINFORCE it reuses each batch for several epochs, clips the policy-ratio
so updates stay small, and uses generalized advantage estimation for lower variance.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import Policy
from .reinforce import ActorCritic


class PPOPolicy(Policy):
    name = "ppo"
    learnable = True

    def __init__(
        self,
        obs_dim: int = 11,
        n_actions: int = 4,
        lr: float = 3e-3,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        clip: float = 0.2,
        epochs: int = 4,
        minibatch: int = 64,
        batch_episodes: int = 32,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        seed: int = 0,
        **_: object,
    ) -> None:
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, n_actions)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, gae_lambda, clip
        self.epochs, self.minibatch, self.batch_episodes = epochs, minibatch, batch_episodes
        self.entropy_coef, self.value_coef = entropy_coef, value_coef
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, obs, env=None, greedy=True):
        logits, _ = self.net(torch.as_tensor(obs).unsqueeze(0))
        if greedy:
            return int(logits.argmax(-1).item())
        return int(torch.distributions.Categorical(logits=logits).sample().item())

    def gae(self, rewards: list[float], values: list[float]) -> tuple[list[float], list[float]]:
        """Advantages and returns for one finished episode (terminal value = 0)."""
        adv, last = [0.0] * len(rewards), 0.0
        for t in reversed(range(len(rewards))):
            next_v = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + self.gamma * next_v - values[t]
            last = delta + self.gamma * self.lam * last
            adv[t] = last
        return adv, [a + v for a, v in zip(adv, values)]

    def train(self, env, episodes: int) -> list[float]:
        history: list[float] = []
        done_eps = 0
        while done_eps < episodes:
            obs_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], []
            for _ in range(min(self.batch_episodes, episodes - done_eps)):
                obs, done, rewards, values = env.reset(), False, [], []
                while not done:
                    with torch.no_grad():
                        logits, v = self.net(torch.as_tensor(obs).unsqueeze(0))
                    dist = torch.distributions.Categorical(logits=logits)
                    a = dist.sample()
                    obs_b.append(obs)
                    act_b.append(int(a.item()))
                    logp_b.append(float(dist.log_prob(a).item()))
                    values.append(float(v.item()))
                    obs, r, done, _ = env.step(int(a.item()))
                    rewards.append(r)
                adv, ret = self.gae(rewards, values)
                adv_b.extend(adv)
                ret_b.extend(ret)
                history.append(sum(rewards))
                done_eps += 1

            o = torch.as_tensor(np.array(obs_b))
            a = torch.as_tensor(act_b)
            old_logp = torch.as_tensor(logp_b)
            adv_t = torch.as_tensor(adv_b, dtype=torch.float32)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8) if len(adv_t) > 1 else adv_t
            ret_t = torch.as_tensor(ret_b, dtype=torch.float32)
            n = len(a)
            for _ in range(self.epochs):
                for idx in np.array_split(self.rng.permutation(n), max(1, n // self.minibatch)):
                    idx_t = torch.as_tensor(idx)
                    logits, v = self.net(o[idx_t])
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = torch.exp(dist.log_prob(a[idx_t]) - old_logp[idx_t])
                    surr = torch.min(
                        ratio * adv_t[idx_t], torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t[idx_t]
                    )
                    loss = (
                        -surr.mean()
                        + self.value_coef * nn.functional.mse_loss(v, ret_t[idx_t])
                        - self.entropy_coef * dist.entropy().mean()
                    )
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                    self.opt.step()
        return history
