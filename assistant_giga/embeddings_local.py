"""Локальные эмбеддинги (fastembed), 384 мерности, без внешних API.

Используется модулем embeddings.py вместо OpenAI text-embedding-3-small.
"""

from __future__ import annotations

import os
from typing import List

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_MODEL = None


def _model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)


def _model():
    global _MODEL
    if _MODEL is None:
        from fastembed import TextEmbedding

        _MODEL = TextEmbedding(model_name=_model_name())
    return _MODEL


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Нормализованные векторы для списка текстов."""
    vectors = []
    for vector in _model().embed(texts):
        array = np.asarray(vector, dtype=np.float32)
        vectors.append(_normalize(array).tolist())
    return vectors


def embed_text(text: str) -> List[float]:
    return embed_texts([text])[0]
