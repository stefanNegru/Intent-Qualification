
import json

from src.intent.parser import parse_intent


def test_parse_intent():
    query = (
        "Find packaging suppliers for cosmetics brands in Europe, "
        "with more than 500 employees."
    )

    intent = parse_intent(query)

    assert intent is not None
    assert intent.structured_filters.employee_count.min == 500

    print(json.dumps(
        intent.model_dump(),
        indent=4,
        ensure_ascii=False
    ))


def test_more_than_employee_count():
    intent = parse_intent("Find companies with more than 500 employees")

    employee_range = intent.structured_filters.employee_count

    assert employee_range.min == 500
    assert employee_range.min_inclusive is False


def test_at_least_employee_count():
    intent = parse_intent("Find companies with at least 500 employees")

    employee_range = intent.structured_filters.employee_count

    assert employee_range.min == 500
    assert employee_range.min_inclusive is True


def test_less_than_employee_count():
    intent = parse_intent("Find companies with less than 1000 employees")

    employee_range = intent.structured_filters.employee_count

    assert employee_range.max == 1000
    assert employee_range.max_inclusive is False


def test_at_most_employee_count():
    intent = parse_intent("Find companies with at most 1000 employees")

    employee_range = intent.structured_filters.employee_count

    assert employee_range.max == 1000
    assert employee_range.max_inclusive is True


def test_between_employee_count():
    intent = parse_intent("Find companies with between 500 and 1000 employees")

    employee_range = intent.structured_filters.employee_count

    assert employee_range.min == 500
    assert employee_range.max == 1000
    assert employee_range.min_inclusive is True
    assert employee_range.max_inclusive is True
