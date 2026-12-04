import json
from pathlib import Path


def load_companies(dataset_path):
    companies = []

    with open(dataset_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                companies.append(json.loads(line))

    return companies
