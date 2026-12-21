import numpy as np

from toolroute.agents import SourceAgent, SourceSpec, SynthesisAgent, TextIndex
from toolroute.corpus import TOPICS, make_tasks

INDEX = TextIndex()


def test_ranking_is_correct_except_known_near_duplicates():
    """db and paper always rank the right topic first. The search source has two deliberate
    near-duplicate traps (its distillation page mentions BERT, its batch-norm page mentions
    layer normalization), which is part of what makes search the noisy tool."""
    allowed = {("bert", "knowledge distillation"), ("layer normalization", "batch normalization")}
    for src in ("search", "paper", "db"):
        agent = SourceAgent(SourceSpec(src, noise=0.0, cost=0.0), INDEX)
        for task in make_tasks():
            top = agent.topics[agent.rank(task.query)[0]]
            if src == "search":
                assert top == task.topic or (task.topic, top) in allowed
            else:
                assert top == task.topic


def test_noise_free_retrieval_never_repeats_documents():
    agent = SourceAgent(SourceSpec("db", noise=0.0, cost=0.0), INDEX)
    rng, seen = np.random.default_rng(0), set()
    for _ in range(len(TOPICS)):
        idx, _ = agent.retrieve("lora", seen, rng)
        assert idx not in seen
        seen.add(idx)
    assert agent.retrieve("lora", seen, rng) == (-1, "")


def test_synthesis_drops_off_topic_evidence():
    synth = SynthesisAgent(INDEX)
    on, off = TOPICS["lora"]["paper"], TOPICS["resnet"]["search"]
    answer = synth.synthesize("How does LoRA work internally?", [off, on])
    assert on in answer and off not in answer


def test_similarity_is_bounded():
    s = INDEX.similarity(TOPICS["bert"]["db"], TOPICS["bert"]["db"])
    assert 0.99 <= s <= 1.0 + 1e-9
    assert INDEX.similarity("", "anything") == 0.0
