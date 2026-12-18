# Report

This report summarizes the findings of the retrieval and agent experiments performed in this repository.

## Retrieval Measurements

We used an eval of 20 questions and corpus of 2067 unique contexts from the validation split of the `rajpurkar/squad` dataset. We uncovered the following numbers:

- Dense hit@1: 0.50 using `sentence-transformers/all-MiniLM-L6-v2` 384 dimensional embeddings
- BM25 hit@1: 0.70 using Okapi BM25
- Hybrid hit@1: 0.65 using Reciprocal Rank Fusion of Dense + BM25
- Rerank hit@1: 0.85 by reranking hit@20 from BM25 using `cross-encoder/ms-marco-MiniLM-L6-v2`

The grounded rate remained 1.0 for BM25 hit@1 paste compared with the reranked hit@1 paste (judged using `openai/gpt-oss-20b` on Groq).

### Decision

Based on these numbers, my decision would be to use the BM25 embedding with a reranking of the hit@20 to ensure the highest hit@1 number while still ensuring our replies are properly grounded.

## Agent Controls

We also experimented with a agentic harness with features like:
- Step call limits of 3 to prevent budget blowouts from infinite tool calls.
- Permissions filter to ensure multi-tenant data is correctly retrieved for the tenant performing the retrieval.
- Injection testing to ensure user submitted data or retrieved data does not affect system prompt and task instructions.

#### Caveats

The eval was performed on a single machine using a small corpus of data. We are not guaranteeing similar performance on a production system with possibly higher latency. The agent harness experiment was performed with toy data without proper multi-tenancy at scale against a complex, commercial system.