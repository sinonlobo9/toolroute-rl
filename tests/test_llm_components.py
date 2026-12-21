import pytest

from toolroute.corpus import TOPICS, make_tasks
from toolroute.env import STOP, OrchestrationEnv
from toolroute.llm import DiskCache, LLMJudgeScorer, LLMSynthesisAgent


class FakeChat:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def __call__(self, system, user):
        self.calls += 1
        return self.reply(user) if callable(self.reply) else self.reply


def test_disk_cache_persists(tmp_path):
    c = DiskCache(tmp_path / "c.json")
    assert c.get_or_call(("a",), lambda: "x") == "x"
    assert DiskCache(tmp_path / "c.json").get_or_call(("a",), lambda: "never") == "x"


def test_synthesis_is_cached_and_order_independent(tmp_path):
    chat = FakeChat("LoRA adds low-rank updates.")
    agent = LLMSynthesisAgent(chat, cache_path=tmp_path / "s.json")
    a = agent.synthesize("How does LoRA work?", ["doc b", "doc a"])
    b = agent.synthesize("How does LoRA work?", ["doc a", "doc b", "doc a"])
    assert a == b and chat.calls == 1 and agent.cache.hits == 1
    assert agent.synthesize("q", []) == ""


@pytest.mark.parametrize("reply,score", [("8", 0.8), ("Score: 10", 1.0), ("15", 1.0), ("no idea", 0.0)])
def test_judge_parses_and_clamps(tmp_path, reply, score):
    judge = LLMJudgeScorer(FakeChat(reply), cache_path=None)
    assert judge("some answer", "reference") == pytest.approx(score)
    assert judge("", "reference") == 0.0


def test_env_uses_pluggable_components_and_rewards_still_telescope():
    tasks = make_tasks(["lora"])
    synth = LLMSynthesisAgent(FakeChat(lambda u: f"answer from {u.count('- ')} docs"), cache_path=None)
    judge = LLMJudgeScorer(FakeChat(lambda u: "6" if "from 1 docs" in u else "9"), cache_path=None)
    env = OrchestrationEnv(tasks, seed=0, synthesizer=synth, scorer=judge)
    env.reset(tasks[-1])
    total = sum(env.step(a)[1] for a in (2, 1))
    total += env.step(STOP)[1]
    res = env.result()
    assert res.answer.startswith("answer from") and res.final_similarity in (0.6, 0.9)
    assert total == pytest.approx(res.final_similarity - res.total_cost)
    assert TOPICS["lora"]["db"]  # corpus untouched
