"""Orchestration MDP.

At each step the controller chooses one action:

    0 = call SearchAgent, 1 = call PaperAgent, 2 = call DBAgent, 3 = STOP

The SynthesisAgent rebuilds the answer after every call. The reward is the
*improvement* in answer quality (TF-IDF cosine similarity to a hidden reference)
minus the cost of the call. Summed over an episode this telescopes to

    final_similarity - total_tool_cost,

so the optimal policy gathers exactly the evidence it needs and then stops.
The reference is never part of the observation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .agents import DEFAULT_SPECS, SourceSpec, SynthesisAgent, TextIndex, build_agents
from .corpus import SOURCES, Task

ACTIONS: tuple[str, ...] = (*SOURCES, "stop")
STOP = len(ACTIONS) - 1

CUES: dict[str, re.Pattern[str]] = {
    "factual": re.compile(r"\b(who|when|introduced|proposed|origin|published|by whom)\b", re.I),
    "technical": re.compile(r"\b(how does|works?|mechanism|internally|explain)\b", re.I),
    "practical": re.compile(r"\b(used|use|practice|practical|drawbacks|trade-offs)\b", re.I),
    "overview": re.compile(r"\b(overview|complete|summarize)\b", re.I),
}

RELEVANCE_THRESHOLD = 0.12


def query_features(query: str) -> np.ndarray:
    return np.array([1.0 if pat.search(query) else 0.0 for pat in CUES.values()], dtype=np.float32)


@dataclass
class StepInfo:
    action: str
    doc_topic: str | None
    relevant: bool
    similarity: float
    cost: float


@dataclass
class EpisodeResult:
    task_id: str
    task_type: str
    final_similarity: float
    total_cost: float
    n_calls: int
    episode_return: float
    answer: str
    trace: list[StepInfo] = field(default_factory=list)


class OrchestrationEnv:
    obs_dim = len(CUES) + 2 * len(SOURCES) + 1
    n_actions = len(ACTIONS)

    def __init__(
        self,
        tasks: list[Task],
        max_steps: int = 6,
        specs: dict[str, SourceSpec] | None = None,
        seed: int | None = None,
        index: TextIndex | None = None,
        synthesizer=None,
        scorer=None,
    ) -> None:
        if not tasks:
            raise ValueError("need at least one task")
        self.tasks = tasks
        self.max_steps = max_steps
        self.specs = specs or DEFAULT_SPECS
        self.index = index or TextIndex()
        self.agents = build_agents(self.index, self.specs)
        # Defaults are fast and deterministic; pass LLM-based components from toolroute.llm to swap them in.
        self.synth = synthesizer or SynthesisAgent(self.index)
        self.scorer = scorer or self.index.similarity
        self.rng = np.random.default_rng(seed)
        self.task: Task | None = None

    # ------------------------------------------------------------------ core API
    def reset(self, task: Task | None = None) -> np.ndarray:
        self.task = task if task is not None else self.tasks[int(self.rng.integers(len(self.tasks)))]
        self.t = 0
        self.evidence: list[str] = []
        self.seen: dict[str, set[int]] = {s: set() for s in SOURCES}
        self.calls = np.zeros(len(SOURCES), dtype=np.float32)
        self.found = np.zeros(len(SOURCES), dtype=np.float32)
        self.answer = ""
        self.similarity = 0.0
        self.total_cost = 0.0
        self.trace: list[StepInfo] = []
        self.done = False
        return self._obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.done or self.task is None:
            raise RuntimeError("call reset() before step()")
        if not 0 <= action < self.n_actions:
            raise ValueError(f"invalid action {action}")

        self.t += 1
        if action == STOP:
            self.done = True
            self.trace.append(StepInfo("stop", None, False, self.similarity, 0.0))
            return self._obs(), 0.0, True, {}

        source = SOURCES[action]
        agent = self.agents[source]
        idx, doc = agent.retrieve(self.task.query, self.seen[source], self.rng)
        cost = agent.spec.cost
        relevant = False
        topic = None
        if idx >= 0:
            self.seen[source].add(idx)
            topic = agent.topics[idx]
            relevant = self.index.similarity(self.task.query, doc) >= RELEVANCE_THRESHOLD
            self.evidence.append(doc)
            if relevant:
                self.found[action] = 1.0
        self.calls[action] += 1

        self.answer = self.synth.synthesize(self.task.query, self.evidence)
        new_sim = self.scorer(self.answer, self.task.reference)
        reward = (new_sim - self.similarity) - cost
        self.similarity = new_sim
        self.total_cost += cost
        self.trace.append(StepInfo(source, topic, relevant, new_sim, cost))

        if self.t >= self.max_steps:
            self.done = True
        return self._obs(), float(reward), self.done, {}

    def _obs(self) -> np.ndarray:
        q = query_features(self.task.query) if self.task else np.zeros(len(CUES), np.float32)
        return np.concatenate([q, self.calls / self.max_steps, self.found, [self.t / self.max_steps]]).astype(
            np.float32
        )

    # ------------------------------------------------------------------ helpers
    def result(self) -> EpisodeResult:
        assert self.task is not None
        return EpisodeResult(
            task_id=self.task.task_id,
            task_type=self.task.task_type,
            final_similarity=self.similarity,
            total_cost=self.total_cost,
            n_calls=int(self.calls.sum()),
            episode_return=self.similarity - self.total_cost,
            answer=self.answer,
            trace=list(self.trace),
        )
