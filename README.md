# AI Engineering Learning Portfolio

This repository is a hands-on learning path and portfolio of small projects for AI engineering and Forward Deployed Engineer (FDE) work. It moves from neural network and transformer fundamentals into retrieval, evaluation, model adaptation, and tool-using agents, with daily learning notes alongside runnable code. The projects are deliberately scoped experiments that show implementation choices and measured tradeoffs.

## Main artifacts

| Artifact | What to explore |
| --- | --- |
| [Retrieval and agent evaluation report](experiments/eval/report.md) | SQuAD retrieval measurements, the BM25 plus reranking decision, and agent-control experiments. |
| [LoRA adapter](https://huggingface.co/GVRV/ag_news_lora) | DistilBERT AG News adapter; [full fine-tuned comparison](https://huggingface.co/GVRV/ag_news). |
| [RAG scripts and notes](experiments/rag/README.md) | Retrieval, grounded answering, evaluation loop, permissions filter, and [daily experiment notes](notes/day-42.md), [reranking](notes/day-43.md), [grounding](notes/day-44.md), and [tenant/injection checks](notes/day-45.md). |
| [MCP server and client](experiments/mcp/server.py) · [client](experiments/mcp/client.py) | Minimal stdio MCP server exposing an `add` tool and a client that discovers and calls it. |
| [Portfolio summary](PORTFOLIO.md) | Three short, hiring-manager-oriented summaries of measured work. |

## Run key examples

Run commands from the repository root with the project dependencies installed (for example, `uv sync`).

- RAG grounded answer: `uv run python experiments/rag/ask.py "What day was the Super Bowl played on?"` (requires `GROQ_API_KEY` in `.env`; see [RAG docs](experiments/rag/README.md)).
- RAG evaluation harness: `cd experiments/rag && uv run python eval_loop.py runs/audit20.jsonl` (requires model access credentials; details in the [RAG docs](experiments/rag/README.md)).
- AG News classifier: `uv run python experiments/classify/classify.py "Wall Street shares fall after the rate decision"` (downloads the published model; see [classifier docs](experiments/classify/README.md)).
- MCP demo: `cd experiments/mcp && uv run python client.py` (starts `server.py` over stdio and calls `add`).

## Scope and limitations

These are small, local experiments. The retrieval comparison uses 20 audit questions, and the agent permission and injection checks use toy data. The repository does not claim production latency, multi-tenant scale, or performance on a large or representative evaluation set; the measurements are evidence for learning and design decisions, not production guarantees.
