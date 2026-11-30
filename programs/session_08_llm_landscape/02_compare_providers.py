"""
Session 8 - Part 5 - OpenAI vs Gemini (vs a local Ollama model) on YOUR prompts.

The best benchmark is your own: put 5-10 real prompts from your work in PROMPTS.
Providers without a key (or Ollama not running) are skipped automatically.

Run: python 02_compare_providers.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import os, time
from common.config import OPENAI_MODEL, GEMINI_MODEL, OLLAMA_MODEL

PROMPTS = ["Explain RAG to a beginner in 3 sentences.",
           "Translate to Telugu: 'Learning never stops.'"]


def ask_openai(p):
    from common.config import openai_client
    return openai_client().responses.create(model=OPENAI_MODEL, input=p, max_output_tokens=300).output_text


def ask_gemini(p):
    from common.config import gemini_client, gemini_config
    return gemini_client().models.generate_content(model=GEMINI_MODEL, contents=p,
                                                   config=gemini_config(max_output_tokens=300)).text


def ask_ollama(p):
    import ollama
    return ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": p}])["message"]["content"]


PROVIDERS = {}
if os.getenv("OPENAI_API_KEY"): PROVIDERS[f"OpenAI {OPENAI_MODEL}"] = ask_openai
if os.getenv("GEMINI_API_KEY"): PROVIDERS[f"Gemini {GEMINI_MODEL}"] = ask_gemini
PROVIDERS[f"Ollama {OLLAMA_MODEL}"] = ask_ollama

for p in PROMPTS:
    print("=" * 80, "\nPROMPT:", p)
    for name, fn in PROVIDERS.items():
        t0 = time.time()
        try:
            ans = fn(p)
            print(f"\n--- {name} ({time.time() - t0:.1f}s)\n{ans[:400]}")
        except Exception as e:                          # missing key, network, Ollama not running...
            print(f"\n--- {name}: skipped ({type(e).__name__}: {str(e)[:80]})")
