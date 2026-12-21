"""Optional LLM components: an abstractive SynthesisAgent and an LLM-as-judge reward.

RL needs thousands of episodes, so every LLM call is cached on disk, keyed by its exact
input. The environment only ever sees a limited number of distinct evidence sets per task,
so after the first few hundred episodes almost every call is a cache hit.

    from toolroute.llm import LLMSynthesisAgent, LLMJudgeScorer, OpenAIChat
    chat = OpenAIChat("gpt-4o-mini")
    env = OrchestrationEnv(tasks, synthesizer=LLMSynthesisAgent(chat), scorer=LLMJudgeScorer(chat))
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

Chat = Callable[[str, str], str]  # (system, user) -> reply


class DiskCache:
    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, str] = {}
        self.hits = self.misses = 0
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text())

    def get_or_call(self, key_parts: tuple, fn: Callable[[], str]) -> str:
        key = hashlib.sha1(json.dumps(key_parts).encode()).hexdigest()
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        self.data[key] = fn()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data))
        return self.data[key]


class OpenAIChat:
    """Any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM...)."""

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None, temperature: float = 0.0) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url)
        self.model, self.temperature = model, temperature

    def __call__(self, system: str, user: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return r.choices[0].message.content or ""


class LLMSynthesisAgent:
    SYSTEM = "You write concise, factual answers using ONLY the evidence given. Ignore evidence about other topics."

    def __init__(self, chat: Chat, cache_path: str | Path | None = ".cache/synthesis.json") -> None:
        self.chat, self.cache = chat, DiskCache(cache_path)

    def synthesize(self, query: str, evidence: list[str]) -> str:
        unique = sorted(set(evidence))
        if not unique:
            return ""
        user = (
            f"Question: {query}\n\nEvidence:\n"
            + "\n".join(f"- {e}" for e in unique)
            + "\n\nAnswer in at most 4 sentences."
        )
        return self.cache.get_or_call(("synth", query, unique), lambda: self.chat(self.SYSTEM, user)).strip()


class LLMJudgeScorer:
    """Scores an answer against the reference on a 0-10 scale, returned as 0-1."""

    SYSTEM = "You grade answers. Reply with a single integer from 0 to 10 and nothing else."
    PROMPT = (
        "Reference answer:\n{reference}\n\nCandidate answer:\n{answer}\n\n"
        "How completely and correctly does the candidate cover the facts in the reference? "
        "0 = nothing correct, 10 = every fact covered with no errors. Penalise wrong or off-topic statements."
    )

    def __init__(self, chat: Chat, cache_path: str | Path | None = ".cache/judge.json") -> None:
        self.chat, self.cache = chat, DiskCache(cache_path)

    def __call__(self, answer: str, reference: str) -> float:
        if not answer.strip():
            return 0.0
        raw = self.cache.get_or_call(
            ("judge", answer, reference),
            lambda: self.chat(self.SYSTEM, self.PROMPT.format(reference=reference, answer=answer)),
        )
        m = re.search(r"\d+(?:\.\d+)?", raw)
        return min(max(float(m.group(0)) / 10 if m else 0.0, 0.0), 1.0)
