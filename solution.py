import argparse
import json
from pathlib import Path

import numpy as np

from src.data.loader import load_companies
from src.data.cleaner import clean_companies

from src.intent.parser import parse_intent

from src.search.structured_filter import (
    apply_structured_filters
)

from src.search.semantic_search import (
    generate_company_embeddings,
    semantic_search,
)

from src.search.field_semantic_search import (
    generate_company_field_embeddings,
    save_company_field_embeddings,
    load_company_field_embeddings,
    select_company_field_embeddings,
    field_semantic_search,
)

from src.ranking.relevance_filter import (
    find_relevance_boundary
)


DATASET_PATH = Path(__file__).parent / "data" / "companies.jsonl"
# EMBEDDINGS_PATH = Path(__file__).parent / "data" / "company_embeddings.npy"
EMBEDDINGS_PATH = Path(__file__).parent / "data" / "company_embeddings.npz"

# OUTPUT_PATH = Path(__file__).parent / "output" / "results.json"
OUTPUT_PATH = (Path(__file__).parent / "output" / "results.json")
RELEVANT_OUTPUT_PATH = (Path(__file__).parent / "output" / "relevant_results.json")

def generate_embeddings(companies: list[dict]) -> None:
    """Generates embeddings for a list of companies."""

    field_embeddings = generate_company_field_embeddings(companies)

    save_company_field_embeddings(
        field_embeddings,
        EMBEDDINGS_PATH,
    )

    print(f"Saved field embeddings to {EMBEDDINGS_PATH}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--build-embeddings",
        action="store_true",
        help="Generate and save company embeddings."
    )

    args = parser.parse_args()

    companies = load_companies(DATASET_PATH)
    companies = clean_companies(companies)

    print(f"Loaded companies: {len(companies)}")

    # Generate and save company embeddings
    if args.build_embeddings:
        generate_embeddings(companies)
        return

    # Parse user query
    user_query = (
        # "Find petroleum refining and fuel distribution companies in Romania."
        # "Find companies specialized in the supply and distribution of lubricants for the industrial and automotive"
        # "Public software companies with more than 1,000 employees"
        #"Food and beverage manufacturers in France"
         "Companies in China that could supply packaging materials for a direct-to-consumer cosmetics brand"
        # "Construction companies in the United States with revenue over $50 million"
        #"Pharmaceutical companies in Switzerland"
        #"B2B SaaS companies providing HR solutions in Europe"
        #"Clean energy startups founded after 2018 with fewer than 200 employees"
        #"Fast-growing fintech companies competing with traditional banks in Europe"
        #"E-commerce companies using Shopify or similar platforms"
        #"Companies supplying packaging for cosmetics brands"
    )

    query = input("Enter your query: ")

    intent = parse_intent(query)
    print("\nParsed Query Intent:")
    print(intent.model_dump_json(indent=4))

    # #############################################################################
    #                               filtering
    # #############################################################################
    filtered_companies, filtered_indices = apply_structured_filters(
        companies,
        intent.structured_filters,
    )

    print(f"Companies after structured filtering: {len(filtered_companies)}")


    # #############################################################################
    #                           Field-level semantic search
    # #############################################################################
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            "Field embeddings not found. "
            "Run: python solution.py --build-embeddings"
        )

    field_embeddings = load_company_field_embeddings(EMBEDDINGS_PATH)

    print("Loaded existing field-level embeddings.")

    # Load existing company embeddings
    filtered_field_embeddings = select_company_field_embeddings(
        field_embeddings,
        filtered_indices,
    )

    # Perform field-level semantic search
    results = field_semantic_search(
        intent.semantic_query,
        filtered_companies,
        filtered_field_embeddings,
    )

    field_output = {
        "query": query,
        "total_results": len(results),
        "companies": [
            {
                **company,
                "similarity_score": score,
                "field_scores": field_scores,
            }
            for company, score, field_scores in results
        ],
    }


    # Save field-level results to JSON
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(field_output, file, indent=4, ensure_ascii=False)

    print(f"Field-level results saved to {RELEVANT_OUTPUT_PATH}")
    print(f"Total field-level results: {len(results)}")


    search_result = find_relevance_boundary(
        query=query,
        ranked_companies=[company for company, score, field_scores in results],
    )

    boundary = search_result["boundary_index"]

    relevant_results = results[:boundary + 1]

    print(f"Estimated relevance boundary: {boundary}")
    print(f"Relevant companies: {len(relevant_results)}")
    print(f"Binary search iterations: {search_result['iterations']}")

    relevant_field_output = {
        "query": query,
        "total_results": len(relevant_results),
        "boundary_index": boundary,
        "iterations": search_result["iterations"],
        "history": search_result["history"],
        "companies": [
            {
                **company,
                "similarity_score": score,
                "field_scores": field_scores,
            }
            for company, score, field_scores in relevant_results
        ],
    }

    # Save field-level results to JSON
    with open(RELEVANT_OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(relevant_field_output, file, indent=4, ensure_ascii=False)





if __name__ == "__main__":
    main()
