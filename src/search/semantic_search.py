import numpy as np
from src.search.semantic_utils import (
    get_embedding_model,
    calculate_cosine_similarity,
    format_value
)

from src.models import SemanticQuery


def build_query_text(query: SemanticQuery) -> str:
    """Builds a semantic text representation of the user intent."""
    fields = {
        "Description": query.description,
        "Core Offerings": query.core_offerings,
        "Industry": query.industry,
        "Target Markets": query.target_markets,
        "Business Model": query.business_model,
    }

    lines = []

    for label, value in fields.items():
        formatted_value = format_value(value)

        if formatted_value:
            lines.append(f"{label}: {formatted_value}")

    return "\n".join(lines)


def build_company_text(company: dict) -> str:
    """Builds a semantic text representation of a company."""
    primary_naics = company.get("primary_naics")

    industry = company.get("industry")

    if industry is None and isinstance(primary_naics, dict):
        industry = primary_naics.get("label")

    fields = {
        "Description": company.get("description"),
        "Core Offerings": company.get("core_offerings"),
        "Industry": industry,
        "Target Markets": company.get("target_markets"),
        "Business Model": company.get("business_model"),
    }

    lines = []

    for label, value in fields.items():
        formatted_value = format_value(value)

        if formatted_value:
            lines.append(f"{label}: {formatted_value}")

    return "\n".join(lines)


def generate_query_embedding(query: SemanticQuery) -> np.ndarray:
    """Generates an embedding for the user query."""
    query_text = build_query_text(query)

    if not query_text:
        raise ValueError("Cannot generate an embedding for an empty query.")

    model = get_embedding_model()

    embedding = model.encode(
        f"query: {query_text}",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return embedding


def generate_company_embeddings(
    companies: list[dict],
    batch_size: int = 32,
) -> np.ndarray:
    """Generates embeddings for a list of companies."""
    if not companies:
        return np.empty((0, 384), dtype=np.float32)

    company_texts = [
        build_company_text(company)
        for company in companies
    ]

    empty_indices = [
        index
        for index, text in enumerate(company_texts)
        if not text
    ]

    if empty_indices:
        raise ValueError(
            f"Companies at indices {empty_indices} have no semantic information."
        )

    passages = [
        f"passage: {text}"
        for text in company_texts
    ]

    model = get_embedding_model()

    embeddings = model.encode(
        passages,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    return embeddings



def semantic_search(
    query: SemanticQuery,
    companies: list[dict],
    company_embeddings: np.ndarray,
) -> list[tuple[dict, float]]:
    """Ranks companies by semantic similarity to the query."""

    if not companies:
        return []

    if len(companies) != len(company_embeddings):
        raise ValueError(
            "The number of companies must match the number of embeddings."
        )

    query_embedding = generate_query_embedding(query)

    similarities = calculate_cosine_similarity(
        query_embedding,
        company_embeddings,
    )

    ranked_results = sorted(
        zip(companies, similarities),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        (company, float(score))
        for company, score in ranked_results
    ]
