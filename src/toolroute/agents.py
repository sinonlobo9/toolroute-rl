"""Specialist agents.

* :class:`SourceAgent` wraps one knowledge source (search, paper, db). Each source
  has its own reliability (probability of returning an off-topic document) and
  cost, mimicking real tools: a web search is cheap but noisy, a structured
  database is cheap and reliable but narrow, a paper index is precise but slow.
* :class:`SynthesisAgent` ranks the gathered evidence sentences against the
  query and composes the final answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .corpus import SOURCES, TOPICS


@dataclass(frozen=True)
class SourceSpec:
    name: str
    noise: float  # probability a call returns a random off-topic document
    cost: float  # reward penalty per call


DEFAULT_SPECS: dict[str, SourceSpec] = {
    "search": SourceSpec("search", noise=0.30, cost=0.03),
    "paper": SourceSpec("paper", noise=0.15, cost=0.05),
    "db": SourceSpec("db", noise=0.05, cost=0.02),
}

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


# Words that express the *intent* of a query rather than its subject. Removing them
# makes query-document similarity reflect topical relevance.
INTENT_WORDS = {
    "who",
    "when",
    "introduced",
    "proposed",
    "published",
    "origin",
    "whom",
    "first",
    "works",
    "work",
    "internally",
    "explain",
    "mechanism",
    "describe",
    "behind",
    "used",
    "use",
    "practice",
    "practical",
    "drawbacks",
    "trade",
    "offs",
    "uses",
    "complete",
    "overview",
    "summarize",
    "give",
    "it",
    "how",
}


class TextIndex:
    """A single TF-IDF space shared by all agents and by the reward function."""

    def __init__(self) -> None:
        corpus = [doc for docs in TOPICS.values() for doc in docs.values()]
        stop = sorted(ENGLISH_STOP_WORDS | INTENT_WORDS)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=stop)
        self.vectorizer.fit(corpus + list(TOPICS))

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = self.vectorizer.transform(texts)
        return np.asarray(mat.todense())  # rows are L2-normalised

    def similarity(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        va, vb = self.embed([a, b])
        return float(va @ vb)


class SourceAgent:
    def __init__(self, spec: SourceSpec, index: TextIndex) -> None:
        self.spec = spec
        self.index = index
        self.topics = sorted(TOPICS)
        self.docs = [TOPICS[t][spec.name] for t in self.topics]
        self.doc_vecs = index.embed(self.docs)

    def rank(self, query: str) -> list[int]:
        q = self.index.embed([query])[0]
        return list(np.argsort(-(self.doc_vecs @ q)))

    def retrieve(self, query: str, already: set[int], rng: np.random.Generator) -> tuple[int, str]:
        """Return the best not-yet-returned document, or a random one with prob ``noise``."""
        unseen = [i for i in self.rank(query) if i not in already]
        if not unseen:
            return -1, ""
        if rng.random() < self.spec.noise and len(unseen) > 1:
            pick = int(rng.choice(unseen[1:]))
        else:
            pick = unseen[0]
        return pick, self.docs[pick]


class SynthesisAgent:
    """Evidence re-ranking + extractive synthesis.

    Documents whose similarity to the query falls below ``min_doc_sim`` are treated as
    off-topic and discarded (so noisy tool results do not pollute the answer). The
    remaining documents are de-duplicated and ordered by relevance.
    """

    def __init__(self, index: TextIndex, min_doc_sim: float = 0.12, max_docs: int = 4) -> None:
        self.index = index
        self.min_doc_sim = min_doc_sim
        self.max_docs = max_docs

    def relevance(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0)
        q = self.index.embed([query])[0]
        return self.index.embed(docs) @ q

    def synthesize(self, query: str, evidence: list[str]) -> str:
        unique = list(dict.fromkeys(evidence))
        if not unique:
            return ""
        sims = self.relevance(query, unique)
        keep = [i for i in np.argsort(-sims) if sims[i] >= self.min_doc_sim][: self.max_docs]
        return " ".join(unique[i] for i in keep)


def build_agents(index: TextIndex, specs: dict[str, SourceSpec] | None = None) -> dict[str, SourceAgent]:
    specs = specs or DEFAULT_SPECS
    return {name: SourceAgent(specs[name], index) for name in SOURCES}
