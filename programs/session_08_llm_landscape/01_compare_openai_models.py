"""
Session 8 - Part 5 - Compare OpenAI model tiers on the same prompts.

Measures: answer, latency, input/output tokens. Prices change often, so fill PRICES
from https://openai.com/api/pricing (USD per 1M tokens) to see cost per call.

Run: python 01_compare_openai_models.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import time
from common.config import openai_client, OPENAI_MODEL, OPENAI_SMART_MODEL

client = openai_client()
MODELS = [OPENAI_MODEL, OPENAI_SMART_MODEL]
PRICES = {}   # e.g. {"gpt-4.1-mini": (input_price, output_price)}  <- fill in yourself
PROMPTS = [
    "Write a Python function to merge overlapping intervals. Include time complexity.",
    "A bat and a ball cost $1.10 total. The bat costs $1 more than the ball. Ball price? Answer briefly.",
]

for prompt in PROMPTS:
    print("=" * 80, "\nPROMPT:", prompt[:75])
    for model in MODELS:
        t0 = time.time()
        r = client.responses.create(model=model, input=prompt, max_output_tokens=600)
        dt = time.time() - t0
        u = r.usage
        cost = ""
        if model in PRICES:
            pin, pout = PRICES[model]
            cost = f", ${(u.input_tokens * pin + u.output_tokens * pout) / 1e6:.5f}"
        print(f"\n--- {model} ({dt:.1f}s, {u.input_tokens} in / {u.output_tokens} out{cost})")
        print(r.output_text[:500])
