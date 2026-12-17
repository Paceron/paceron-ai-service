"""Índice híbrido: coseno con BGE-M3 + BM25, 50/50 sobre candidatos normalizados."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paceron_harness.rag.bm25 import BM25, tokenize_es
from paceron_harness.rag.corpus import Corpus, Section
from paceron_harness.rag.embedder import Embedder

CANDIDATES = 20
SEMANTIC_WEIGHT = 0.5
NO_RESULTS = "No results for that search."


@dataclass(frozen=True)
class Hit:
    """Un resultado con sus puntajes: `score` es el combinado (0–1); `semantic` el coseno y `lexical` el BM25 crudos."""

    section: Section
    score: float
    semantic: float
    lexical: float


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


class Index:
    def __init__(self, corpus: Corpus, embedder: Embedder, vectors: np.ndarray):
        self.corpus = corpus
        self.embedder = embedder
        self.vectors = vectors
        self.bm25 = BM25([tokenize_es(_lexical_text(corpus, s)) for s in corpus.sections])

    @classmethod
    def build(cls, corpus: Corpus, embedder: Embedder, cache_dir: Path | None) -> Index:
        cache = None
        if cache_dir is not None:
            cache = Path(cache_dir) / f"index-{corpus.hash[:16]}-{embedder.name}.npy"
            if cache.exists():
                vectors = np.load(cache)
                if vectors.shape[0] == len(corpus.sections):
                    return cls(corpus, embedder, vectors)

        texts = [_dense_text(corpus, s) for s in corpus.sections]
        vectors = embedder.encode(texts) if texts else np.zeros((0, 1), dtype=np.float32)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
        return cls(corpus, embedder, vectors)

    def search(self, query: str, roles: Iterable[str], k: int = 3) -> list[Section]:
        return [h.section for h in self.search_scored(query, roles, k)]

    def search_scored(self, query: str, roles: Iterable[str], k: int = 3) -> list[Hit]:
        terms = tokenize_es(query)
        if not terms:
            return []
        roles = set(roles)
        sections = self.corpus.sections
        allowed = np.array([i for i, s in enumerate(sections) if s.role == "both" or s.role in roles])
        if allowed.size == 0:
            return []

        semantic = self.vectors[allowed] @ self.embedder.encode([query])[0]
        lexical = self.bm25.scores(terms)[allowed]

        candidates = np.union1d(
            np.argsort(-semantic, kind="stable")[:CANDIDATES],
            np.argsort(-lexical, kind="stable")[:CANDIDATES],
        )
        final = SEMANTIC_WEIGHT * _minmax(semantic[candidates]) + (1 - SEMANTIC_WEIGHT) * _minmax(
            lexical[candidates]
        )
        ranked = sorted(
            zip(final.tolist(), candidates.tolist()),
            key=lambda fc: (-fc[0], sections[allowed[fc[1]]].id),
        )
        return [
            Hit(sections[allowed[c]], float(f), float(semantic[c]), float(lexical[c]))
            for f, c in ranked[:k]
        ]


def _dense_text(corpus: Corpus, s: Section) -> str:
    area = corpus.areas.get(s.area)
    head = f"{area.title}\n{area.text}\n\n" if area else ""
    return f"{head}{s.title}\n{s.text}"


def _lexical_text(corpus: Corpus, s: Section) -> str:
    area = corpus.areas.get(s.area)
    return f"{area.title if area else ''} {s.title} {s.text}"


def format_results(sections: list[Section], corpus: Corpus) -> str:
    if not sections:
        return NO_RESULTS
    blocks: list[str] = []
    seen_areas: set[str] = set()
    for s in sections:
        if s.area not in seen_areas and s.area in corpus.areas:
            seen_areas.add(s.area)
            a = corpus.areas[s.area]
            blocks.append(f'<area id="{a.id}" title="{a.title}">\n{a.text}\n</area>')
        blocks.append(f'<doc id="{s.id}" title="{s.title}">\n{s.text}\n</doc>')
    return "\n\n".join(blocks)
