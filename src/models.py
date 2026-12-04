from typing import Optional
from pydantic import BaseModel, Field


class NumericRange(BaseModel):
    min: Optional[float] = None
    max: Optional[float] = None
    min_inclusive: bool = True
    max_inclusive: bool = True


class StructuredFilters(BaseModel):
    country_codes: list[str] = Field(default_factory=list)
    town: Optional[str] = None
    region_name: Optional[str] = None

    employee_count: Optional[NumericRange] = None
    revenue: Optional[NumericRange] = None
    year_founded: Optional[NumericRange] = None

    is_public: Optional[bool] = None


class SemanticQuery(BaseModel):
    description: str = ""
    core_offerings: str = ""
    industry: str = ""
    target_markets: str = ""
    business_model: list[str] = Field(default_factory=list)


class QueryIntent(BaseModel):
    structured_filters: StructuredFilters
    semantic_query: SemanticQuery
