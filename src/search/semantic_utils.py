from functools import lru_cache
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.models import SemanticQuery


MODEL_NAME = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Loads the embedding model once and reuses it."""
    return SentenceTransformer(MODEL_NAME)


def format_value(value: Any) -> str | None:
    """Converts a field value into readable text."""
    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    if isinstance(value, list):
        items = [format_value(item) for item in value]
        items = [item for item in items if item]
        return ", ".join(items) if items else None

    if isinstance(value, dict):
        items = [format_value(item) for item in value.values()]
        items = [item for item in items if item]
        return ", ".join(items) if items else None

    return str(value)


def calculate_cosine_similarity(
    query_embedding: np.ndarray,
    company_embeddings: np.ndarray,
) -> np.ndarray:
    """Calculates cosine similarity between one query and multiple companies."""
    query_embedding = np.asarray(query_embedding)
    company_embeddings = np.asarray(company_embeddings)

    if company_embeddings.size == 0:
        return np.array([], dtype=np.float32)

    if query_embedding.ndim != 1:
        raise ValueError("Query embedding must be a one-dimensional vector.")

    if company_embeddings.ndim != 2:
        raise ValueError("Company embeddings must be a two-dimensional array.")

    if query_embedding.shape[0] != company_embeddings.shape[1]:
        raise ValueError("Query and company embeddings must have the same dimensions.")

    dot_products = company_embeddings @ query_embedding

    query_norm = np.linalg.norm(query_embedding)
    company_norms = np.linalg.norm(company_embeddings, axis=1)

    denominators = company_norms * query_norm

    similarities = np.divide(
        dot_products,
        denominators,
        out=np.zeros_like(dot_products, dtype=np.float32),
        where=denominators != 0,
    )

    return similarities