import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
MODEL = os.getenv("LLM_MODEL")

if not API_KEY:
    raise RuntimeError("LLM_API_KEY is not set.")

if not BASE_URL:
    raise RuntimeError("LLM_BASE_URL is not set.")

if not MODEL:
    raise RuntimeError("LLM_MODEL is not set.")


client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)


def generate_structured_response(
    messages: list[dict],
    response_schema: dict,
    schema_name: str
) -> str:

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": response_schema
            }
        },
        reasoning_effort="none",
        temperature=0.1,
        max_tokens=2048,
        stream=False
    )

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise RuntimeError("The model response was truncated.")

    content = choice.message.content

    if not content:
        raise RuntimeError(
            f"The model returned an empty response. "
            f"Refusal: {choice.message.refusal}"
        )

    return content