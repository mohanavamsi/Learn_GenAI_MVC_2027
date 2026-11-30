# Session 11 – Working with LLM APIs (Programs)

> **Level:** 🟡 Intermediate · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~15

First run `python 00_make_sample_data.py`. It creates `data/sales_chart.png` and `data/report.pdf`.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_robust_client_*.py` | Retries with backoff, timeouts, logging, token totals, truncation warnings. OpenAI's SDK retries for you; the Gemini version shows the loop by hand. |
| 2 | `02_streaming_*.py` | Time to first token vs total time |
| 3 | `03_multimodal_*.py` | Images and PDFs as input; files cost tokens |
| 4 | `04_async_concurrency_*.py` | asyncio with a semaphore to stay within rate limits |

Best practices: keep keys in `.env`, never call the API from frontend code, and log every call.

Exercises: `exercises/homework_streaming_chat.py`.
