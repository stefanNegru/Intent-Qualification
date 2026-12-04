# Intent Qualification

## 3.1 Approach

### System Architecture

The solution uses a multi-stage pipeline combining structured filtering, semantic search, and LLM-based relevance evaluation.

The main components are:

1. **Data Loading and Cleaning**
   - Loads company records from the JSONL dataset.
   - Normalizes company attributes, including address and industry information.
   - Handles missing and inconsistently formatted values.

2. **Intent Parsing**
   - Converts the user's natural-language query into a structured representation.
   - Extracts explicit constraints such as geographic location, employee count, revenue, founding year, and public status.
   - Produces a semantic representation containing the business description, core offerings, industry, target markets, and business model.
   - Uses a combination of rule-based processing and an LLM to interpret the query.

3. **Structured Filtering**
   - Applies deterministic filters before semantic search.
   - Removes companies that explicitly violate the requested constraints.
   - Treats missing numerical information as unknown rather than automatically excluding the company. This avoids discarding potentially relevant companies simply because their profiles are incomplete.

4. **Field-Level Semantic Search**
   - Uses the local `intfloat/multilingual-e5-small` embedding model.
   - Generates separate embeddings for different semantic company attributes, including description, core offerings, industry, target markets, and business model.
   - Compares query and company embeddings field by field.
   - Combines the resulting similarities using weighted aggregation.
   - Ranks companies by their semantic similarity to the interpreted query.

5. **LLM-Based Relevance Evaluation**
   - Semantic similarity alone does not establish whether a company actually satisfies the user's intent.
   - The relevance evaluator receives the original query and batches of company profiles.
   - It evaluates whether each company is genuinely relevant, considering its business activities, products, services, and capabilities.
   - It returns a structured classification containing a relevance decision and an explanation for each company.

6. **Relevance Boundary Estimation**
   - Uses a binary-search-inspired procedure over the semantically ranked companies.
   - At each iteration, selects a batch around the midpoint of the current search interval and asks the LLM to classify its members.
   - If more than the configured minimum number of companies are relevant, the search continues toward lower semantic scores. Otherwise, it continues toward higher scores.
   - The resulting boundary estimates where relevant companies stop being sufficiently concentrated in the ranking.

### Component Interaction

The overall pipeline is:

```text
Natural Language Query
          |
          v
     Intent Parser
          |
          v
 Structured Filtering <----- Cleaned Company Dataset
          |
          v
   Semantic Search
          |
          v
 Ranked Company Profiles
          |
          v
 LLM Relevance Evaluation
          |
          v
 Relevance Boundary Estimation
          |
          v
      Final Results
```

### Why This Design?

The main motivation was to separate different aspects of company qualification.

Structured filters are effective for explicit constraints because they provide deterministic and interpretable decisions. Semantic search handles concepts that cannot be reliably expressed as exact field comparisons. Finally, the LLM evaluates whether a company actually fulfills the requested business role.

For example, a query asking for food and beverage manufacturers should not automatically return distributors, retailers, or companies that merely operate in the same broad industry.

Using separate semantic fields also makes it possible to assign different importance to different types of company information instead of relying on a single embedding of the entire profile.

The final LLM stage addresses a limitation of semantic similarity: two profiles can be textually similar while describing companies with substantially different business activities.

---

## 3.2 Tradeoffs

The solution prioritizes a balance between accuracy, cost, speed, and implementation simplicity.

### Accuracy

- Structured constraints are applied deterministically whenever possible.
- Field-level embeddings preserve distinctions between different company attributes.
- LLM-based evaluation provides an additional semantic qualification step.
- The LLM receives the original query rather than relying exclusively on the parser's interpretation.

The main accuracy tradeoff is that the relevance boundary algorithm assumes an approximate relationship between semantic ranking and actual relevance. This assumption is useful but not guaranteed.

### Cost

- Company embeddings are generated locally and can be reused across queries.
- The embedding model does not require an external API call for every company.
- The LLM evaluates multiple companies in a single request instead of making one request per company.
- The binary-search-inspired approach evaluates only a subset of the ranked companies.

This reduces the number of LLM calls, but it also means that some potentially relevant companies may never be individually evaluated.

### Speed

- Structured filtering reduces the number of companies that need semantic evaluation.
- Precomputed embeddings avoid repeating embedding generation for every query.
- Batch classification reduces the number of network round trips to the LLM provider.

The main performance bottleneck is likely to be external LLM inference, particularly when company profiles are large.

### Simplicity

The implementation deliberately avoids introducing a complex ranking or classification framework.

It uses:

- Deterministic structured filters.
- Weighted cosine similarity.
- A local embedding model.
- Structured LLM responses.
- A relatively simple binary-search-inspired procedure.

A more sophisticated approach could improve ranking quality, but it would also introduce additional implementation complexity and computational cost.

### Robustness to Missing Data

Missing numerical values are treated as unknown during structured filtering rather than as automatic failures.

For semantic search, missing fields are excluded from the weighted similarity aggregation. This prevents absent information from contributing an artificial similarity score.

However, missing or outdated company descriptions can still affect both semantic ranking and LLM classification.

---

## 3.3 Error Analysis

The system has not been evaluated against a complete, manually labeled ground-truth dataset. Therefore, its observed performance should be interpreted as qualitative rather than as a measured precision or recall score.

Several types of errors are possible.

### Potential False Positives

1. **Broad industry similarity**

   A company may have a relevant industry classification but perform a different business activity.

   For example, a food distributor may receive a relatively high semantic score for a query asking specifically for food manufacturers.

2. **Geographic ambiguity**

   A company may operate in several countries or serve customers in a requested country without being headquartered or having manufacturing operations there.

   A query asking for manufacturers in France may therefore retrieve a company that sells products in France but manufactures elsewhere.

3. **Overlapping business activities**

   A company may manufacture some products but not the specific products or components requested by the user.

   A broad company description may make it appear more relevant than it actually is.

### Potential False Negatives

1. **Incomplete company profiles**

   A company may genuinely provide a requested product or service, but its description may not contain enough detail for the embedding model or LLM to identify the match.

2. **Implicit capabilities**

   A company may manufacture a relevant product without explicitly mentioning the target industry or application in its profile.

3. **Missing attributes**

   Missing information about products, markets, or business activities may reduce semantic similarity and make a relevant company less likely to be examined by the LLM.

### Observed Misclassifications

The following examples should be populated using actual results from the evaluation dataset:

| Query                                     | Company        | Expected classification | Actual classification | Explanation            |
| ----------------------------------------- | -------------- | ----------------------- | --------------------- | ---------------------- |
| Food and beverage manufacturers in France | [Company name] | Relevant / Irrelevant   | [LLM result]          | [Reason for the error] |
| [Query]                                   | [Company name] | Relevant / Irrelevant   | [LLM result]          | [Reason for the error] |

These examples should be selected from cases where the LLM classification disagrees with a manual assessment of the company profile.

The most important limitation is that the system's final boundary is estimated from a small number of batches. It does not guarantee that every company before the boundary is relevant or that every company after it is irrelevant.

---

## 3.4 Scaling

The current dataset contains approximately 500 companies. Scaling the system to 100,000 companies per query would require improvements in several areas.

### 1. Vector Search Infrastructure

Instead of loading and comparing all company embeddings in memory, I would use a vector database or a dedicated approximate nearest neighbor index, such as FAISS.

This would allow efficient retrieval of the top candidate companies without computing similarity against every company for every query.

### 2. Structured Filtering at Scale

Structured attributes could be stored in a relational database or an analytical database with indexes on frequently used fields.

Geographic and numerical constraints could then be applied before vector retrieval, reducing the candidate set.

### 3. Improved Ranking Pipeline

I would use a multi-stage retrieval architecture:

1. Apply structured filters.
2. Retrieve a larger candidate set using vector search.
3. Rerank candidates using a cross-encoder or another more precise relevance model.
4. Apply LLM-based qualification only to ambiguous or high-value candidates.

A cross-encoder would allow direct comparison between the query and company profile, potentially improving relevance estimation over embedding similarity alone.

### 4. More Efficient LLM Evaluation

At larger scale, sending full company profiles to an LLM would become expensive.

I would investigate:

- More compact company representations.
- Caching classification results.
- Parallel batch processing with controlled concurrency.
- Smaller specialized classification models.
- LLM evaluation only for candidates where the relevance score is uncertain.

### 5. Incremental Embedding Updates

Company embeddings should be generated when a profile is created or updated rather than regenerated for every query.

This would make the system more efficient and allow the vector index to be updated incrementally.

---

## 3.5 Failure Modes

The system can produce confident but incorrect results in several situations.

### 1. Incorrect or Outdated Company Information

If a company profile contains outdated descriptions, incorrect industry classifications, or inaccurate geographic information, both the embedding model and the LLM may produce incorrect conclusions.

The LLM cannot reliably correct information that is absent or incorrect in its input.

### 2. Semantic Similarity Does Not Guarantee Relevance

A company may rank highly because its description contains similar terminology, even though its actual business activities do not match the requested role.

This is particularly important for queries involving distinctions such as manufacturers versus distributors, suppliers versus service providers, or producers versus retailers.

### 3. LLM Classification Errors

The LLM may misunderstand the user's intent, infer capabilities that are not supported by the profile, or interpret ambiguous descriptions incorrectly.

Structured output validation ensures that the response follows the expected schema, but it does not guarantee that the classification itself is correct.

### 4. Non-Monotonic Relevance

The binary-search-inspired procedure assumes that relevance generally decreases as semantic similarity decreases.

In practice, a company with a lower semantic score may still be highly relevant, while a company with a higher score may be irrelevant.

Consequently, the estimated boundary may exclude relevant companies or retain irrelevant ones.

### Production Monitoring

To detect these failures, I would monitor:

- **Structured filter statistics:** number of companies removed by each constraint and the number of companies with unknown attribute values.
- **Retrieval quality:** semantic score distributions and the number of candidates retrieved.
- **LLM behavior:** classification distributions, malformed responses, latency, token consumption, and API errors.
- **Boundary behavior:** number of iterations, selected batch positions, and relevance counts per batch.
- **Classification quality:** periodically reviewed samples of relevant and irrelevant predictions, including false positives and false negatives.
- **Data quality:** missing attributes, stale company profiles, and inconsistent company information.

I would also maintain a manually labeled evaluation dataset covering different query types. This would make it possible to measure precision, recall, and other ranking metrics and detect regressions after changes to the parser, embedding model, or LLM prompt.

### Future Improvements

The improvements I would prioritize are:

1. Build a manually labeled evaluation dataset and measure precision and recall.
2. Improve the relevance boundary estimation to reduce the risk of missing relevant companies.
3. Experiment with cross-encoder reranking.
4. Improve company profile normalization and data completeness.
5. Introduce caching and a vector index for larger datasets.

The current architecture provides a practical balance between deterministic filtering, semantic retrieval, and contextual relevance evaluation. Its main limitation is that the final qualification still depends on incomplete company data, LLM judgments, and an approximate assumption about the relationship between semantic similarity and relevance.
