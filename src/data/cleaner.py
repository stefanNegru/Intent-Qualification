import ast


def normalize_value(value):
    if not isinstance(value, str):
        return value

    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def clean_company(company):
    company = company.copy()

    fields = [
        "address",
        "primary_naics",
        "secondary_naics"
    ]

    for field in fields:
        value = company.get(field)

        if value is not None:
            company[field] = normalize_value(value)

    return company


def clean_companies(companies):
    return [
        clean_company(company)
        for company in companies
    ]
