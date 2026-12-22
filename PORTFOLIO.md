# Selected Work

## Retrieval pipeline

On a 20-question SQuAD audit, dense retrieval reached hit@1 0.50, BM25 0.70, and dense plus BM25 hybrid 0.65. Reranking BM25's top 20 with a cross-encoder reached 0.85 hit@1, with a 1.00 judged grounded rate in the comparison reported. The resulting design keeps BM25 candidate retrieval and adds reranking for the best observed hit@1. [See the evaluation report](experiments/eval/report.md).

## Adapter

The AG News DistilBERT LoRA run trained 741,124 of 67,697,672 parameters (about 1.1%). Its test accuracy was 0.9026, compared with 0.9441 for full fine-tuning, a 4.15 percentage point difference. This records a parameter-efficient tradeoff rather than claiming adapter parity with full fine-tuning. [View the adapter on Hugging Face](https://huggingface.co/GVRV/ag_news_lora) and [the full model](https://huggingface.co/GVRV/ag_news).

## Agent controls

The agent loop caps execution at three tool calls and stops with a budget message when that limit is reached. A tenant filter runs before ranking or model calls; in the toy two-tenant check, Globex did not receive Acme paragraphs. Direct-injection and delimiter-injection test cases did not produce the injected `LEAKED` response. These checks demonstrate the control logic on toy data, not multi-tenant production security. [See the evaluation report](experiments/eval/report.md) and [control notes](notes/day-45.md).
