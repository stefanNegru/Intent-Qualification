
from pydantic import BaseModel, ConfigDict, Field

from src.llm_client import generate_structured_response


class CompanyRelevance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_index: int
    relevant: bool
    reason: str


class RelevanceBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results: list[CompanyRelevance]


def build_company_text(company: dict) -> str:
    """Converts all non-null company fields into readable text."""

    lines = []

    for field, value in company.items():
        if value is not None:
            lines.append(f"{field}: {value}")

    return "\n".join(lines)


def classify_companies(
    query: str,
    companies: list[dict],
) -> list[CompanyRelevance]:
    """Classifies companies according to their relevance to the query."""

    company_entries = []

    for index, company in enumerate(companies):
        company_text = build_company_text(company)

        company_entries.append(
            f"Company index: {index}\n{company_text}"
        )

    companies_text = "\n\n".join(company_entries)

    messages = [
        {
            "role": "system",
            "content": """
You are an expert company relevance evaluator.

Your task is to determine whether each company is relevant to the user's query.

Evaluate relevance based on the company's actual business activities,
products, services, capabilities, and other available information.

Consider the specific role requested in the query.
For example, distinguish manufacturers, suppliers, distributors,
service providers, and software companies when relevant.

Do not assume that a company is relevant merely because it operates
in the same broad industry.

A company is relevant when the available information provides
sufficient evidence that it matches the user's intent.

Do not invent information that is not present in the company data.

Return one classification for every company, preserving its company index.
"""
        },
        {
            "role": "user",
            "content": f"""
Query:
{query}

Companies:
{companies_text}
"""
        }
    ]

    response = generate_structured_response(
        messages=messages,
        response_schema=RelevanceBatch.model_json_schema(),
        schema_name="relevance_batch",
    )

    result = RelevanceBatch.model_validate_json(response)

    actual_indices = [
        item.company_index for item in result.results
    ]

    expected_indices = set(range(len(companies)))

    if (
        len(actual_indices) != len(companies)
        or set(actual_indices) != expected_indices
    ):
        raise ValueError(
            "LLM returned missing, duplicate, or invalid company indices."
        )

    return sorted(
        result.results,
        key=lambda item: item.company_index
    )



def find_relevance_boundary(
    query: str,
    ranked_companies: list[dict],
    batch_size: int = 10,
    min_relevant: int = 5,
) -> dict:
    """Estimates the relevance boundary using binary search."""

    low = 0
    high = len(ranked_companies) - 1

    history = []

    while low <= high:
        midpoint = (low + high) // 2

        # Select a batch centered around the midpoint.
        start = max(0, midpoint - batch_size // 2)
        end = min(len(ranked_companies), start + batch_size)

        # Keep the batch size when approaching the end of the list.
        start = max(0, end - batch_size)

        batch = ranked_companies[start:end]

        results = classify_companies(query, batch)

        relevant_count = sum(
            result.relevant for result in results
        )

        history.append({
            "midpoint": midpoint,
            "batch_start": start,
            "batch_end": end,
            "relevant_count": relevant_count,
        })

        if relevant_count > min_relevant:
            # Enough relevant companies: search lower in the ranking.
            low = midpoint + 1
        else:
            # Not enough relevant companies: search higher in the ranking.
            high = midpoint - 1

    return {
        "boundary_index": high,
        "iterations": len(history),
        "history": history,
    }