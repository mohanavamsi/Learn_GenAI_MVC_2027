# Session 12 – Tokens, Context, Caching and Cost (Programs)

> **Level:** 🟡 Intermediate · **API key:** for programs 2-3 (program 1 OpenAI version needs none) · **GPU:** no · **Gemini free-tier requests:** ~5 + chat

First run `python 00_make_manual.py`. It creates `data/manual.txt`, about 4,000 tokens.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_count_tokens_*.py` | Count tokens before sending; set a budget and trim; cost math |
| 2 | `02_prompt_caching_*.py` | Static prefix first; cached tokens show up from the 2nd call (both providers cache automatically) |
| 3 | `03_memory_compaction_*.py` | History grows every turn; summarise old turns to cut input tokens |

Exercises: `exercises/homework_monthly_cost.py`.
