def nullable(schema: dict) -> dict:
    """Make a JSON Schema value nullable."""
    return {
        "anyOf": [
            schema,
            {"type": "null"}
        ]
    }


def build_response_schema() -> dict:
    numeric_range_schema = {
        "type": "object",
        "properties": {
            "min": {
                "type": ["number", "null"]
            },
            "max": {
                "type": ["number", "null"]
            },
            "min_inclusive": {
                "type": "boolean"
            },
            "max_inclusive": {
                "type": "boolean"
            }
        },
        "required": [
            "min",
            "max",
            "min_inclusive",
            "max_inclusive"
        ],
        "additionalProperties": False
    }

    structured_filters_schema = {
        "type": "object",
        "properties": {
            "country_codes": {
                "type": "array",
                "items": {"type": "string"}
            },
            "town": nullable({"type": "string"}),
            "region_name": nullable({"type": "string"}),
            "employee_count": nullable(numeric_range_schema),
            "revenue": nullable(numeric_range_schema),
            "year_founded": nullable(numeric_range_schema),
            "is_public": nullable({"type": "boolean"})
        },
        "required": [
            "country_codes",
            "town",
            "region_name",
            "employee_count",
            "revenue",
            "year_founded",
            "is_public"
        ],
        "additionalProperties": False
    }

    semantic_query_schema = {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
            "core_offerings": {"type": "string"},
            "industry": {"type": "string"},
            "target_markets": {"type": "string"},
            "business_model": {
                "type": "array",
                "items": {"type": "string"}
            }
        },
        "required": [
            "description",
            "core_offerings",
            "industry",
            "target_markets",
            "business_model"
        ],
        "additionalProperties": False
    }

    return {
        "type": "object",
        "properties": {
            "structured_filters": structured_filters_schema,
            "semantic_query": semantic_query_schema
        },
        "required": [
            "structured_filters",
            "semantic_query"
        ],
        "additionalProperties": False
    }