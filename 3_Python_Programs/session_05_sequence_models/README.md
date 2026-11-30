# Session 5 – RNNs, LSTMs and Why Attention Was Needed (Programs)

> **Level:** 🟡 Intermediate · **API key:** not needed · **GPU:** no (CPU is fine, a few minutes)

**No API key needed.** These programs need `torch` (`pip install -r ../requirements-gpu.txt`).

## Run order
| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_char_lstm.py` | Next-character prediction; the hidden state; samples improving step by step; temperature |
| 2 | `02_attention_intuition.py` | The decoder looks back at every source word with softmax weights |
| 3 | `03_next_token_llm.py` | A real LLM (GPT-2, local and free) does the same job as your LSTM: see its next-token probabilities |

Replace `data/input.txt` with a longer text (Project Gutenberg books work well) for better results.

## Exercises
- `exercises/homework_gru.py`: compare an LSTM with a GRU. The solution is in `exercises/solutions/`.
