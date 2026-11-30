# MVC – Learning Generative AI in 30 Sessions: Programs

Runnable, commented programs for every session of the [MVC YouTube series](https://www.youtube.com/@mohanavamsichidipilli) by **Mohana Vamsi Chidipilli**.
Every program that calls an LLM comes in two versions, **`*_openai.py`** and **`*_gemini.py`**. Both versions have the same structure, so you can compare the two APIs line by line.

## 1. One-time setup

> **New to Python or programming?** Follow **[GETTING_STARTED.md](GETTING_STARTED.md)**. It walks you from an empty computer to your first AI program in about 30 minutes, with fixes for common problems.

Quick version for experienced users:

```bash
# Windows (PowerShell), from this folder:
powershell -ExecutionPolicy Bypass -File setup.ps1          # basic install; add -Full for all sessions
.\.venv\Scripts\Activate.ps1

# macOS / Linux:
bash setup.sh                                               # basic install; add --full for all sessions
source .venv/bin/activate

python check_setup.py            # checks Python, packages and keys; add --online to test the keys
```

| Install | File | Covers |
|---|---|---|
| Basic (2–5 min) | `requirements-basic.txt` | Sessions 1, 2 and 7–12 |
| Full (10–20 min) | `requirements.txt` | All sessions except the GPU programs |
| GPU extras | `requirements-gpu.txt` | Training and image programs (Sessions 3, 5–7, 20–25); Google Colab works |

Open `.env` (the setup creates it) and paste in at least one key:

| Key | Where to get it | Notes |
|---|---|---|
| `GEMINI_API_KEY` | https://aistudio.google.com/apikey | A free tier is available, but it's small: about **20 requests per day per model** |
| `OPENAI_API_KEY` | https://platform.openai.com/api-keys | Paid, pay as you go |

Model names are set in `.env`, not in the code. Providers rename models often, so update them there.

## 2. How to run a program

```bash
cd session_01_what_is_genai
python 01_first_call_gemini.py
```

Every session folder contains:
- `README.md`: the run order, what each program teaches, and what you need (level, key, GPU, free-tier requests)
- `NN_topic_openai.py` / `NN_topic_gemini.py`: the demos. Programs without an LLM have a single version.
- `00_make_*.py`: creates sample data, where a session needs it. Run it first.
- `data/`: sample inputs
- `exercises/`: homework starters with TODOs, and `exercises/solutions/`

### How to read a program
Every program follows the same layout, so once you can read one you can read them all:

```python
"""
Session 9 - Part 5, Demo 2 - Reusable prompt templates (Gemini).   <- which session and lesson

What it shows, in a few plain sentences.                             <- read this first

Run:      python 02_templates_gemini.py      (1 request)             <- the command (and free-tier cost)
Expected: 5 bullet points ...                                        <- what a successful run looks like
Try:      change audience= and run again                             <- a small experiment for you
"""
# Setup line (same in every program) ...                             <- skip it: it just finds common/
import sys, pathlib; sys.path.append(...)
from common.config import gemini_client, GEMINI_MODEL                <- keys + model names come from .env

# STEP 1: ...                                                        <- follow the STEP comments in order
# STEP 2: ...
```

**Suggested way to study:** run the program once, read the docstring and the STEP comments, compare the
`_gemini.py` and `_openai.py` versions side by side, then do the "Try" experiment and the exercise.

### Mini projects
[`mini_projects/`](mini_projects/) has 7 small, complete Streamlit apps (chatbot, RAG, resume matcher, receipts,
travel agent, transcript summarizer, chat with your data). Run one with `streamlit run app.py` in its folder.

## 3. Folder map

| Module | Sessions |
|---|---|
| 1. Foundations | `session_01_what_is_genai` · `02_ai_ml_dl_math` · `03_neural_networks` · `04_nlp_tokens_embeddings` · `05_sequence_models` · `06_transformers` |
| 2. LLMs | `07_how_llms_are_trained` · `08_llm_landscape` · `09_prompt_engineering` · `10_advanced_prompting` · `11_llm_apis` · `12_tokens_context_cost` |
| 3. Building apps | `13_embeddings_vector_db` · `14_rag_basics` · `15_rag_advanced` · `16_frameworks` · `17_tool_use` · `18_ai_agents` · `19_multi_agent_mcp` |
| 4. Customizing models | `20_fine_tuning_basics` · `21_lora_qlora` · `22_rlhf_dpo` · `23_local_models` |
| 5. Beyond text | `24_image_generation` · `25_multimodal` · `26_code_generation` |
| 6. Production | `27_evaluation` · `28_safety_security` · `29_deployment` · `30_capstone` |

## 4. Shared code

`common/config.py` loads `.env` and does the following:
- prints a friendly message when a key is missing
- creates one shared client per provider. The Gemini client retries rate-limit errors automatically;
  OpenAI requests give up after 15 s if the network is blocked, instead of hanging for minutes.
- `gemini_config()` builds the Gemini config with "thinking" switched off by default for short demos. Session 10 shows how to switch it on.
- `data_path(__file__, "file")` finds a file in the session's `data/` folder.
- explains common API problems in plain English. Instead of a long traceback you get a short box:
  ```
  [problem] Gemini free-tier DAILY limit reached (429)
    What it means: The free tier allows only about 20 requests per day for EACH model ...
    How to fix:    Option 1: wait until tomorrow ...
  ```
  Bugs in your own code still show the normal Python traceback. Set `SHOW_TRACEBACK=1` in `.env` to always see full details.

## 5. Working on the Gemini free tier

The free tier allows about **20 requests per day for each model**, and each session README shows roughly how
many requests the session uses. To keep going when you hit the limit:
1. Run `python check_setup.py --models` to see the models your key can use.
2. Change `GEMINI_MODEL` in `.env` to another one. Every model has its **own** daily limit. Models tested with the
   course programs: `gemini-3.5-flash-lite` (the default), `gemini-3.1-flash-lite`, `gemini-3-flash-preview`, `gemini-2.5-flash`.
   If a model answers "Thinking level MINIMAL is not supported", add `GEMINI_THINKING_LEVEL=low` to `.env`.
3. Programs that need no key never use your quota: almost all of Sessions 2-7, 13, 21 and 23, plus parts of
   12, 14, 15, 28 and 30. Each session README says which programs need a key.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `[setup needed] ... is not set` | Add the key to `.env` |
| `404 model not found` / "no longer available" | Change the model name in `.env`. The message often names the replacement; `python check_setup.py --models` lists what your key can use. |
| `429` and "per day" | Gemini free-tier daily limit for that model. Switch `GEMINI_MODEL` (see section 5), wait until tomorrow, or enable billing. |
| `429` without "per day" | Too many requests per minute. Wait a minute. |
| `insufficient_quota` | Your OpenAI account has no credit. Add some, or use the `_gemini.py` version. |
| `503` / "high demand" | The provider is busy. Try again later or switch to another model. |
| `SSL: CERTIFICATE_VERIFY_FAILED` / timeouts | A company proxy is intercepting traffic. Try a home network or ask IT for the root certificate. |
| `ModuleNotFoundError` | Activate `.venv`, then run `pip install -r requirements.txt` (or `requirements-gpu.txt`) |
| `No module named 'mcp.server.fastmcp'` | `pip install "mcp[cli]>=1.2,<2"` (Session 19 uses mcp 1.x) |
| A chat program won't stop | Type `quit`, or press **Ctrl+C** |
| Training is extremely slow | Use a GPU: Google Colab, then Runtime > T4 GPU |
