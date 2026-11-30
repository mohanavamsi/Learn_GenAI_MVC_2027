# Session 1 – What is Generative AI? (Programs)

> **Level:** 🟢 Beginner · **API key:** Gemini (free) or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~15

**Goal:** make your first LLM call, see what temperature does, and build a chatbot. Then explain why the chatbot "remembers" things.

## Setup checklist
**First time?** Follow [../GETTING_STARTED.md](../GETTING_STARTED.md) step by step. It takes about 30 minutes, from installing Python to running the program below.

1. Run the one-time setup in the `3_Python_Programs/` folder: `setup.ps1` (Windows) or `setup.sh` (macOS/Linux).
2. Paste `GEMINI_API_KEY` (free) and/or `OPENAI_API_KEY` into `3_Python_Programs/.env`.
3. Activate the environment and run `python check_setup.py` from `3_Python_Programs/`. It should say "All good".
4. `cd session_01_what_is_genai`, then run the programs below.

## Run order (each program has an OpenAI and a Gemini version)
| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_first_call_openai.py` / `01_first_call_gemini.py` | Client, model, prompt, response, token usage. Compare the two SDKs side by side. |
| 2 | `02_temperature_*.py` | Temperature: at 0 the runs are nearly identical, at 1 they vary. Generation is sampling. |
| 3 | `03_chatbot_*.py` | The model has no memory; the app resends the history. Watch input tokens grow each turn. |

## Exercises
- `exercises/homework_temperature.py`: a starter with TODOs. The solution is in `exercises/solutions/`.

## Troubleshooting
- `[setup needed] ... is not set`: your key is missing from `3_Python_Programs/.env`.
- `404` / `model not found` / "no longer available": update the model name in `.env`. The error message often names
  the replacement, and `python check_setup.py --models` lists the models your key can use.
- Gemini free tier `429`: if the message says **per day**, you used today's ~20 requests for that model. Switch
  `GEMINI_MODEL` in `.env` to another model (each has its own daily limit) or wait until tomorrow. Otherwise wait a minute.
- Stuck in the chatbot? Type `quit`, or press **Ctrl+C**.

Every program prints a short **[problem] ... How to fix** box for these common errors.
