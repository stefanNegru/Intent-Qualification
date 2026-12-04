from typing import Any

from src.models import StructuredFilters, NumericRange


def normalize_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    value = value.strip().casefold()
    return value or None


def to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return None

    return None


def matches_numeric_range(
    value: Any,
    numeric_range: NumericRange | None
) -> bool:
    """
    Returns False only when a known numeric value violates the range.
    Missing or invalid values are treated as UNKNOWN and pass the filter.
    """
    if numeric_range is None:
        return True

    number = to_number(value)

    if number is None:
        return True

    if numeric_range.min is not None:
        if number < numeric_range.min:
            return False

        if (
            number == numeric_range.min
            and not numeric_range.min_inclusive
        ):
            return False

    if numeric_range.max is not None:
        if number > numeric_range.max:
            return False

        if (
            number == numeric_range.max
            and not numeric_range.max_inclusive
        ):
            return False

    return True


def matches_location(
    company: dict,
    field_name: str,
    requested_values: str | list[str] | None
) -> bool:
    if requested_values is None or requested_values == []:
        return True

    address = company.get("address")

    if not isinstance(address, dict):
        return True

    company_value = normalize_text(address.get(field_name))

    if company_value is None:
        return True

    if isinstance(requested_values, str):
        requested_values = [requested_values]

    normalized_values = {
        normalize_text(value)
        for value in requested_values
    }

    return company_value in normalized_values


def matches_boolean(
    company_value: Any,
    requested_value: bool | None
) -> bool:
    if requested_value is None:
        return True

    if not isinstance(company_value, bool):
        return True

    return company_value == requested_value


def company_matches_filters(
    company: dict,
    filters: StructuredFilters
) -> bool:
    address = company.get("address")
    if not isinstance(address, dict):
        address = {}

    if not matches_location(
        company, "country_code", filters.country_codes
    ):
        return False

    if not matches_location(
        company,
        "town",
        filters.town
    ):
        return False

    if not matches_location(
        company,
        "region_name",
        filters.region_name
    ):
        return False

    if not matches_numeric_range(
        company.get("employee_count"),
        filters.employee_count
    ):
        return False

    if not matches_numeric_range(
        company.get("revenue"),
        filters.revenue
    ):
        return False

    if not matches_numeric_range(
        company.get("year_founded"),
        filters.year_founded
    ):
        return False

    if not matches_boolean(
        company.get("is_public"),
        filters.is_public
    ):
        return False

    return True


def apply_structured_filters(
    companies: list[dict],
    filters: StructuredFilters,
) -> tuple[list[dict], list[int]]:

    filtered_companies = []
    filtered_indices = []

    for index, company in enumerate(companies):
        if company_matches_filters(company, filters):
            filtered_companies.append(company)
            filtered_indices.append(index)

    return filtered_companies, filtered_indices
