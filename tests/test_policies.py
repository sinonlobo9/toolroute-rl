import numpy as np
import pytest
import torch

from toolroute.corpus import make_tasks
from toolroute.env import OrchestrationEnv
from toolroute.policies import POLICIES, SingleToolRouter
from toolroute.policies.base import run_episode
from toolroute.policies.dqn import ReplayBuffer
from toolroute.policies.reinforce import ReinforcePolicy

TASKS = make_tasks(["lora", "resnet", "bert"])


@pytest.mark.parametrize("name", list(POLICIES))
def test_every_policy_completes_episodes(name):
    env = OrchestrationEnv(TASKS, seed=0)
    policy = POLICIES[name](obs_dim=env.obs_dim, n_actions=env.n_actions, seed=0)
    if policy.learnable:
        history = policy.train(env, 40)
        assert len(history) == 40 and all(np.isfinite(history))
    res = run_episode(policy, env, TASKS[0])
    assert 0 <= res.n_calls <= env.max_steps


def test_single_tool_router_calls_exactly_one_tool():
    env = OrchestrationEnv(TASKS, seed=0)
    for t in TASKS:
        assert run_episode(SingleToolRouter(), env, t).n_calls == 1


def test_reinforce_discounted_returns():
    p = ReinforcePolicy(gamma=0.5)
    assert p._returns([1.0, 1.0, 1.0]) == pytest.approx([1.75, 1.5, 1.0])


def test_replay_buffer_sampling_shapes():
    buf = ReplayBuffer(100)
    for i in range(10):
        buf.push(np.zeros(3, np.float32), i % 4, 0.1, np.ones(3, np.float32), 0.0)
    s, a, r, s2, d = buf.sample(4)
    assert s.shape == (4, 3) and a.dtype == torch.long and d.shape == (4,)


def test_dqn_learns_better_than_random_on_small_problem():
    env = OrchestrationEnv(TASKS, seed=0)
    dqn = POLICIES["dqn"](obs_dim=env.obs_dim, n_actions=env.n_actions, seed=0, eps_decay_steps=1500)
    dqn.train(env, 600)
    rnd = POLICIES["random"](seed=0)
    eval_env = OrchestrationEnv(TASKS, seed=1)
    dqn_ret = np.mean([run_episode(dqn, eval_env, t).episode_return for t in TASKS for _ in range(3)])
    rnd_ret = np.mean([run_episode(rnd, eval_env, t).episode_return for t in TASKS for _ in range(3)])
    assert dqn_ret > rnd_ret + 0.15
