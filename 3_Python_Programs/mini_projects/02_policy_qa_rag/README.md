# 📚 Mini Project 2: Company Policy Q&A (RAG)

> **Level:** 🟡 Intermediate · **Builds on:** Sessions 13, 14, 15 · **API key:** Gemini or OpenAI (search is free and local) · **1 request per question**

Ask questions about company policies and get answers that cite their source, or an honest "I couldn't find that".
This is the most common GenAI app in companies.

## Run it
```bash
cd 3_Python_Programs/mini_projects/02_policy_qa_rag
streamlit run app.py
```
The first run downloads a small embedding model (about 90 MB). Three sample policies are in `sample_docs/`.
Upload your own PDF, TXT or Markdown files in the sidebar.

## How it works
```
INDEX (once):  documents -> chunks (one per heading) -> embeddings (local, free) -> vectors in memory
QUERY (each):  question -> embedding -> top-k closest chunks -> <documents> + question -> answer with [citations]
```
| Piece | Where in `app.py` | Session |
|---|---|---|
| Loading PDF/TXT/MD | `read_file()` | 14 |
| Structure-aware chunking (at headings) | `chunk()` | 15 |
| Embeddings + cosine similarity | `build_index()`, `retrieve()` | 13 |
| Grounded prompt + citations + "not found" | `SYSTEM`, the `<documents>` prompt | 14 |
| Show what the model read | the 🔎 expander | 14 |

## Try this
- "What is the CEO's salary?" should get "I couldn't find that". The model must not guess.
- Set top-k to 1, then ask "What do I need to do to claim travel expenses, and how fast is it paid?" Is one chunk enough?
- Upload a PDF of your own, such as a college handbook or a product manual.
- **Vocabulary mismatch:** in `sample_docs/IT_Security_Policy.md`, delete "(such as ChatGPT, Gemini and Copilot)" and ask
  "Can I use ChatGPT with customer data?" again. Retrieval now misses the AI-tools section, because the question and
  the document use different words. Hybrid search, query rewriting or better documents fix this (Session 15).

## Make it yours
- Store the vectors in Chroma so they survive restarts (Session 13, `02_chroma_knowledge_base.py`).
- Add BM25 hybrid search for exact terms (Session 13, `03_hybrid_search.py`) and a reranker (Session 15).
- Rewrite follow-up questions into standalone queries (Session 15, `03_query_rewrite_*.py`).
- Measure quality with a small test set (Session 15, `04_eval_rag_*.py`).
