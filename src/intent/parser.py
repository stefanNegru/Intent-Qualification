from pydantic import ValidationError

from src.llm_client import generate_structured_response
from src.models import QueryIntent
from src.intent.prompts import SYSTEM_PROMPT
from src.intent.schemas import build_response_schema


def parse_intent(query: str) -> QueryIntent:
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    content = generate_structured_response(
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": query.strip()
            }
        ],
        response_schema=build_response_schema(),
        schema_name="query_intent"
    )

    try:
        return QueryIntent.model_validate_json(content)
    except ValidationError as error:
        raise RuntimeError(
            f"The model returned invalid QueryIntent data: {error}"
        ) from error