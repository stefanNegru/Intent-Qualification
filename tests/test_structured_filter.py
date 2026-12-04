from src.models import StructuredFilters, NumericRange
from search.structured_filter import (
    company_matches_filters,
    apply_structured_filters,
)


def test_country_filter():
    filters = StructuredFilters(country_codes=["DE"])

    german_company = {
        "address": {"country_code": "DE"}
    }
    french_company = {
        "address": {"country_code": "FR"}
    }

    assert company_matches_filters(german_company, filters)
    assert not company_matches_filters(french_company, filters)


def test_missing_country_passes():
    filters = StructuredFilters(country_codes=["DE"])

    company = {"operational_name": "Unknown Company"}

    assert company_matches_filters(company, filters)


def test_employee_count_minimum():
    filters = StructuredFilters(
        employee_count=NumericRange(
            min=500,
            min_inclusive=False
        )
    )

    assert company_matches_filters(
        {"employee_count": 700}, filters
    )

    assert not company_matches_filters(
        {"employee_count": 500}, filters
    )

    assert not company_matches_filters(
        {"employee_count": 300}, filters
    )


def test_employee_count_inclusive_minimum():
    filters = StructuredFilters(
        employee_count=NumericRange(
            min=500,
            min_inclusive=True
        )
    )

    assert company_matches_filters(
        {"employee_count": 500}, filters
    )


def test_missing_employee_count_passes():
    filters = StructuredFilters(
        employee_count=NumericRange(min=500)
    )

    assert company_matches_filters({}, filters)


def test_employee_count_range():
    filters = StructuredFilters(
        employee_count=NumericRange(
            min=100,
            max=500,
            min_inclusive=True,
            max_inclusive=False
        )
    )

    assert company_matches_filters(
        {"employee_count": 100}, filters
    )

    assert company_matches_filters(
        {"employee_count": 300}, filters
    )

    assert not company_matches_filters(
        {"employee_count": 500}, filters
    )


def test_public_status():
    filters = StructuredFilters(is_public=True)

    assert company_matches_filters(
        {"is_public": True}, filters
    )

    assert not company_matches_filters(
        {"is_public": False}, filters
    )

    assert company_matches_filters({}, filters)


def test_apply_structured_filters():
    companies = [
        {"operational_name": "A", "employee_count": 700},
        {"operational_name": "B", "employee_count": 300},
        {"operational_name": "C"},
    ]

    filters = StructuredFilters(
        employee_count=NumericRange(min=500)
    )

    result = apply_structured_filters(companies, filters)

    assert [company["operational_name"] for company in result] == [
        "A", "C"
    ]
