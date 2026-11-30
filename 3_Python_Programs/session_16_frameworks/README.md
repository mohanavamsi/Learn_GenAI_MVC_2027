# Session 16 – LangChain, LlamaIndex and When You Don't Need Them (Programs)

> **Level:** 🟡 Intermediate · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~6

Needs `../session_14_rag_basics/data/docs`. Run `00_make_docs.py` there first. Framework APIs change often, so pin versions in your own projects.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_rag_langchain_*.py` | LCEL pipes: retriever, format, prompt, model, parser. Only the model line changes between providers. |
| 2 (optional) | `02_rag_llamaindex_*.py` | The same app in about 10 lines; source nodes give citations |
| 3 | `03_agent_langgraph_*.py` | The Session 17-18 agent loop rebuilt as a graph: nodes, edges, state; watch agent -> tools -> agent |

Compare with `../session_14_rag_basics/01_rag_app_*.py` (plain Python).
