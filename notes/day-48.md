# Scratchpad

From the evals, I'm fetching the following numbers:

- Dense hit@1: 0.50 (see `day-42.md`)
- BM25 hit@1: 0.70 (see `day-42.md`)
- Hybrid hit@1: 0.65 (see `day-42.md`)
- Rerank hit@1: 0.85 (see `day-43.md`)
- Grounded Rate (BM25 paste vs rerank paste): 1.00 for both (see `day-44.md`)
- Step-cap behaviour: 3 tool calls (see `experiments/rag/agent.py`)
- Permissions filter result: For multi-tenant data stores (see `day-45.md`)
- LoRA Adapter Size and trainable parameters: 741,124 out of total 67,697,672 (~1.1%) (see `day-37.md`)

# Notes

Stages kept: BM25 hit@20, rerank hit@1
Stages dropped: Dense
One sentence on the strongest result: BM25 hit@20 + rerank hit@1 gave us the best result with proper grounded replies for a neglible performance hit.

What I still find shaky, in full sentences:
- Nothing for today.