# Intent Qualification

A company search and qualification system that identifies businesses matching a natural-language query.

The solution combines structured filtering, semantic search, and LLM-based relevance evaluation to distinguish companies that are genuinely relevant from those that are only semantically similar.

## Architecture

The system follows a multi-stage pipeline:

1. **Data Loading and Cleaning** – Loads and normalizes company profiles.
2. **Intent Parsing** – Extracts structured constraints and semantic information from the user's query.
3. **Structured Filtering** – Removes companies that violate explicit query constraints.
4. **Semantic Search** – Uses `intfloat/multilingual-e5-small` to generate field-level embeddings and rank companies by semantic similarity.
5. **LLM Relevance Evaluation** – Evaluates batches of companies against the original query.
6. **Relevance Boundary Estimation** – Uses a binary-search-inspired approach to estimate the cutoff in the semantic ranking.

See [WRITEUP.md](WRITEUP.md) for implementation details, design decisions, trade-offs, limitations, and scaling considerations.

## Requirements

- Python 3.10+
- LLM API credentials.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
LLM_API_KEY=your_api_key
LLM_BASE_URL=your_api_base_url
LLM_MODEL=your_model_name
```

Do not commit your `.env` file or expose API credentials.

## Running the Project

The company dataset is expected at:

```text
data/companies.jsonl
```

### 1. Generate embeddings

Run this command once, or whenever the company dataset changes:

```bash
python solution.py --build-embeddings
```

This generates and saves the company embeddings and field-level embeddings.

### 2. Execute a search

```bash
python solution.py
```

The query can be modified in `solution.py`.

### 3. View results

The generated results are saved in:

- `output/results.json` – Semantic search results.
- `output/relevant_results.json` – Field-level semantic search results after relevance boundary estimation.

## Implementation Notes

- Company embeddings are generated locally and reused across queries.
- Multiple companies are evaluated in a single LLM request.
- The LLM returns structured classifications validated using Pydantic.
- The relevance boundary is an estimate based on the assumption that semantic relevance generally decreases with semantic ranking.

The system is designed as a lightweight prototype for qualifying companies based on natural-language business requirements.
