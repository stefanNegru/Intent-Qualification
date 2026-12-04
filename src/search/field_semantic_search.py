import numpy as np

from src.models import SemanticQuery
from src.search.semantic_utils import (
    get_embedding_model,
    format_value,
)


# Default weights for each semantic field.
DEFAULT_WEIGHTS = {
    "description": 0.25,
    "core_offerings": 0.35,
    "industry": 0.25,
    "target_markets": 0.10,
    "business_model": 0.05,
}


def build_query_fields(query: SemanticQuery) -> dict[str, str]:
    """Extracts individual semantic fields from the query."""

    fields = {
        "description": query.description,
        "core_offerings": query.core_offerings,
        "industry": query.industry,
        "target_markets": query.target_markets,
        "business_model": query.business_model,
    }

    return {
        name: formatted
        for name, value in fields.items()
        if (formatted := format_value(value))
    }


def build_company_fields(company: dict) -> dict[str, str]:
    """Extracts individual semantic fields from a company."""

    primary_naics = company.get("primary_naics")

    industry = company.get("industry")

    if industry is None and isinstance(primary_naics, dict):
        industry = primary_naics.get("label")

    fields = {
        "description": company.get("description"),
        "core_offerings": company.get("core_offerings"),
        "industry": industry,
        "target_markets": company.get("target_markets"),
        "business_model": company.get("business_model"),
    }

    return {
        name: formatted
        for name, value in fields.items()
        if (formatted := format_value(value))
    }


def generate_query_field_embeddings(
    query: SemanticQuery,
) -> dict[str, np.ndarray]:
    """Generates a separate embedding for each query field."""

    query_fields = build_query_fields(query)

    if not query_fields:
        raise ValueError("Cannot generate embeddings for an empty query.")

    model = get_embedding_model()

    field_embeddings = {}

    for field_name, field_text in query_fields.items():
        embedding = model.encode(
            f"query: {field_text}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        field_embeddings[field_name] = embedding

    return field_embeddings



def generate_company_field_embeddings(
    companies: list[dict],
    batch_size: int = 32,
) -> dict[str, dict[str, np.ndarray]]:
    """Generates separate embeddings for each semantic company field."""

    if not companies:
        return {
            "embeddings": {},
            "available": {},
        }

    company_fields = [
        build_company_fields(company)
        for company in companies
    ]

    model = get_embedding_model()
    embedding_dimension = model.get_sentence_embedding_dimension()

    field_embeddings = {}
    field_availability = {}

    for field_name in DEFAULT_WEIGHTS:

        embeddings = np.zeros(
            (len(companies), embedding_dimension),
            dtype=np.float32,
        )

        available = np.zeros(len(companies), dtype=bool)

        texts = []
        company_indices = []

        for index, fields in enumerate(company_fields):
            field_text = fields.get(field_name)

            if field_text:
                texts.append(f"passage: {field_text}")
                company_indices.append(index)

        if texts:
            generated_embeddings = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )

            embeddings[company_indices] = generated_embeddings
            available[company_indices] = True

        field_embeddings[field_name] = embeddings
        field_availability[field_name] = available

    return {
        "embeddings": field_embeddings,
        "available": field_availability,
    }



def field_semantic_search(
    query: SemanticQuery,
    companies: list[dict],
    company_embeddings: dict[str, dict[str, np.ndarray]],
    weights: dict[str, float] | None = None,
) -> list[tuple[dict, float, dict[str, float]]]:
    """Ranks companies using field-level semantic similarity."""

    if not companies:
        return []

    if weights is None:
        weights = DEFAULT_WEIGHTS

    query_embeddings = generate_query_field_embeddings(query)

    embeddings_by_field = company_embeddings["embeddings"]
    availability_by_field = company_embeddings["available"]

    num_companies = len(companies)

    weighted_sums = np.zeros(num_companies, dtype=np.float32)
    total_weights = np.zeros(num_companies, dtype=np.float32)

    field_scores = [{} for _ in companies]

    for field_name, query_embedding in query_embeddings.items():

        weight = weights.get(field_name, 0.0)

        if weight <= 0:
            continue

        if field_name not in embeddings_by_field:
            continue

        embeddings = embeddings_by_field[field_name]
        available = availability_by_field[field_name]

        if len(embeddings) != num_companies:
            raise ValueError(
                f"Embedding count mismatch for field: {field_name}"
            )

        if len(available) != num_companies:
            raise ValueError(
                f"Availability count mismatch for field: {field_name}"
            )

        similarities = embeddings @ query_embedding

        weighted_sums[available] += (
            similarities[available] * weight
        )

        total_weights[available] += weight

        for index in np.flatnonzero(available):
            field_scores[index][field_name] = float(
                similarities[index]
            )

    scores = np.divide(
        weighted_sums,
        total_weights,
        out=np.zeros_like(weighted_sums),
        where=total_weights > 0,
    )

    ranked_results = [
        (company, float(score), similarities)
        for company, score, similarities in zip(
            companies,
            scores,
            field_scores,
        )
    ]

    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked_results



def save_company_field_embeddings(
    field_embeddings: dict,
    path,
) -> None:
    """Saves field embeddings in a compressed NumPy archive."""

    arrays = {}

    for field_name, embeddings in field_embeddings["embeddings"].items():
        arrays[f"{field_name}_embeddings"] = embeddings

    for field_name, available in field_embeddings["available"].items():
        arrays[f"{field_name}_available"] = available

    np.savez_compressed(path, **arrays)


def load_company_field_embeddings(path) -> dict:
    """Loads field embeddings from a NumPy archive."""

    field_embeddings = {}
    field_availability = {}

    with np.load(path) as data:
        for field_name in DEFAULT_WEIGHTS:

            embedding_key = f"{field_name}_embeddings"
            available_key = f"{field_name}_available"

            if embedding_key not in data or available_key not in data:
                raise ValueError(
                    f"Missing embedding data for field: {field_name}"
                )

            field_embeddings[field_name] = data[embedding_key]
            field_availability[field_name] = data[available_key]

    return {
        "embeddings": field_embeddings,
        "available": field_availability,
    }


def select_company_field_embeddings(
    field_embeddings: dict,
    indices: list[int],
) -> dict:
    """Selects embeddings corresponding to filtered company indices."""

    return {
        "embeddings": {
            field: embeddings[indices]
            for field, embeddings in field_embeddings["embeddings"].items()
        },
        "available": {
            field: available[indices]
            for field, available in field_embeddings["available"].items()
        },
    }
