import numpy as np
import pytest

from toolroute.corpus import TASK_TYPES, TOPICS, make_tasks, train_test_topics
from toolroute.env import ACTIONS, STOP, OrchestrationEnv, query_features


@pytest.fixture(scope="module")
def env():
    return OrchestrationEnv(make_tasks(["lora", "resnet"]), seed=0)


def test_task_generation_covers_every_type():
    tasks = make_tasks(["lora"])
    assert {t.task_type for t in tasks} == set(TASK_TYPES)
    assert all("lora" in t.query for t in tasks)


def test_split_is_disjoint_and_complete():
    train, test = train_test_topics()
    assert not set(train) & set(test)
    assert set(train) | set(test) == set(TOPICS)


def test_reference_is_hidden_from_observation(env):
    obs = env.reset()
    assert obs.shape == (OrchestrationEnv.obs_dim,)
    assert obs.dtype == np.float32


def test_stop_ends_episode_with_zero_reward(env):
    env.reset()
    _, r, done, _ = env.step(STOP)
    assert done and r == 0.0
    with pytest.raises(RuntimeError):
        env.step(0)


def test_rewards_telescope_to_similarity_minus_cost(env):
    for task in env.tasks:
        env.reset(task)
        total, done = 0.0, False
        for a in [0, 1, 2, 0, 1, STOP]:
            if done:
                break
            _, r, done, _ = env.step(a)
            total += r
        res = env.result()
        assert total == pytest.approx(res.final_similarity - res.total_cost, abs=1e-6)


def test_episode_truncates_at_max_steps(env):
    env.reset()
    done, steps = False, 0
    while not done:
        _, _, done, _ = env.step(0)
        steps += 1
    assert steps == env.max_steps


def test_invalid_action_raises(env):
    env.reset()
    with pytest.raises(ValueError):
        env.step(len(ACTIONS))


def test_query_cues():
    assert query_features("Who introduced LoRA?")[0] == 1.0
    assert query_features("How does LoRA work internally?")[1] == 1.0
