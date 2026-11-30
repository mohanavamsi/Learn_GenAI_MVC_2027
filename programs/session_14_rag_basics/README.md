# Session 14 – RAG Part 1 (Programs)

> **Level:** 🟡 Intermediate · **API key:** Gemini or OpenAI (indexing is free and local) · **GPU:** no · **Gemini free-tier requests:** 1 per question

1. `python 00_make_docs.py` creates two sample PDFs in `data/docs/`. You can add your own PDFs there too.
2. `python rag_index.py` builds the index: load, chunk, embed and store in `rag_db/`. Delete `rag_db/` to re-index.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `rag_index.py` | The indexing pipeline; chunk overlap; metadata for citations |
| 2 | `01_rag_app_*.py` | Retrieve, grounded prompt, cited answer; "I couldn't find that"; print the retrieved chunks |
| 3 | `02_streamlit_ui.py` | `streamlit run 02_streamlit_ui.py`: a web UI with an OpenAI/Gemini switch |

Exercises: `exercises/homework_failure_analysis.py`.
