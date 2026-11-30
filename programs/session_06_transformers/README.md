# Session 6 – Attention and the Transformer (Programs)

> **Level:** 🟡 Intermediate · **API key:** not needed · **GPU:** no (CPU is fine, a few minutes)

**No API key needed.** Needs `torch`.

## Run order
| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_attention_scratch.py` | Q, K and V; scaling; the causal mask; rows sum to 1 |
| 2 | `02_mini_gpt.py` | A full GPT block: multi-head attention, FFN, residuals, LayerNorm, generation. Compare with the Session 5 LSTM. |

## Exercises
- `exercises/homework_attention_target.py`: design Q and K so token 3 attends to token 1. The solution is in `exercises/solutions/`.
