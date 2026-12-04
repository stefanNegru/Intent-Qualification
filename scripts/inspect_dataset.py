

from collections import Counter


def inspect_field(companies, field):
    types = Counter(
        type(company.get(field)).__name__
        for company in companies
    )

    print(f"\n{field}:")
    for data_type, count in types.items():
        print(f"  {data_type}: {count}")

    # Show up to 3 non-null examples
    # examples = [
    #     company[field]
    #     for company in companies
    #     if company.get(field) is not None
    # ][:3]

    examples = {}

    for company in companies:
        value = company.get(field)

        if value is not None:
            data_type = type(value).__name__

            if data_type not in examples:
                examples[data_type] = value

    for data_type, example in examples.items():
        print(f"  Example ({data_type}): {example}")




def inspect_string_values(companies, field):
    print(f"\nString values for {field}:")

    count = 0

    for company in companies:
        value = company.get(field)

        if isinstance(value, str):
            print(value)
            count += 1

            if count == 10:
                break

    print(f"Displayed: {count}")

def inspect_categories(companies, field):
    values = Counter()

    for company in companies:
        value = company.get(field)

        if isinstance(value, list):
            values.update(value)
        elif value is not None:
            values.update([value])

    print(f"\n{field} ({len(values)} unique values):")

    for value, count in values.most_common(20):
        print(f"  {value}: {count}")



def inspect_countries(companies):
    countries = Counter(
        company["address"].get("country_code")
        for company in companies
        if company["address"].get("country_code")
    )

    print("\nCountries:")
    for country, count in countries.most_common():
        print(f"  {country}: {count}")


def inspect_naics(companies):
    naics = Counter(
        company["primary_naics"]["label"]
        for company in companies
        if company.get("primary_naics")
    )

    print(f"\nUnique NAICS industries: {len(naics)}")

    for label, count in naics.most_common(30):
        print(f"  {label}: {count}")




def inspect_companies_by_country(companies, country_code):
    filtered = [
        company
        for company in companies
        if company["address"].get("country_code", "").lower()
        == country_code.lower()
    ]

    print(f"\nCompanies in {country_code.upper()}: {len(filtered)}")

    for company in filtered:
        print("\n" + "=" * 60)

        print("Name:", company.get("operational_name"))
        print("NAICS:", company["primary_naics"].get("label"))
        print("Business model:", company.get("business_model"))
        print("Core offerings:", company.get("core_offerings"))
        print("Description:", company.get("description"))