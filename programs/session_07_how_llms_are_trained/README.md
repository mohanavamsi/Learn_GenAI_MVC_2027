# Session 7 – How LLMs Are Trained (Programs)

> **Level:** 🟡 Intermediate · **API key:** not needed · **GPU:** no (CPU is fine)

**No API key needed.** Programs 2 and 3 need `torch` and `transformers` (`pip install -r ../requirements-gpu.txt`). A CPU is fine.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_compute_calculator.py` | C = 6·N·D; GPU-hours; the Chinchilla rule of about 20 tokens per parameter |
| 2 | `02_perplexity.py` | Next-token loss and perplexity; scrambled text "surprises" the model |
| 3 | `03_base_vs_instruct.py` | A base model continues text; an instruct model follows instructions |

Exercises: `exercises/homework_cost.py`. The solution is in `exercises/solutions/`.
