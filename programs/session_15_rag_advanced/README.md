# Session 15 – RAG Part 2 (Programs)

> **Level:** 🟡 Intermediate · **API key:** for programs 3-4 · **GPU:** no · **Gemini free-tier requests:** ~37 (program 4 alone uses 36)

Needs the Session 14 sample docs and index: run `python ../session_14_rag_basics/00_make_docs.py` first.

| # | Program | Key? | What you'll learn |
|---|---|---|---|
| 1 | `01_chunking_strategies.py` | No | Fixed vs recursive vs structural chunks |
| 2 | `02_rerank.py` | No | Retrieve 20, rerank with a cross-encoder, keep 4 |
| 3 | `03_query_rewrite_*.py` | Yes | Turn a follow-up into a standalone query |
| 4 | `04_eval_rag_*.py` | Yes | recall@k, MRR, LLM-judge correctness and faithfulness; baseline vs reranked |

Test set: `data/rag_tests.json`. It includes one unanswerable question to check abstention.
