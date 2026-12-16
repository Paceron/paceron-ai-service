"""Embedder denso del RAG: BGE-M3 (multilingüe, 1.024 dimensiones, licencia MIT)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

BGE_M3 = "BAAI/bge-m3"


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Una fila por texto, con norma L2 igual a 1."""
        ...


class BGEM3Embedder:
    name = "bge-m3"

    def __init__(self, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # import pesado: solo si se usa

        self._model = SentenceTransformer(BGE_M3, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=8
        ).astype(np.float32)
