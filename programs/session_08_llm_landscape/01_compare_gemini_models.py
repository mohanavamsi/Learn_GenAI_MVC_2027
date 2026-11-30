"""
Session 8 - Part 5 - Compare Gemini model tiers on the same prompts.
Fill PRICES from https://ai.google.dev/pricing to see cost per call.

Run: python 01_compare_gemini_models.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import time
from common.config import gemini_client, gemini_config, GEMINI_MODEL, GEMINI_SMART_MODEL

client = gemini_client()
MODELS = [GEMINI_MODEL, GEMINI_SMART_MODEL]
PRICES = {}   # e.g. {"gemini-2.5-flash": (input_price, output_price)}  <- fill in yourself
PROMPTS = [
    "Write a Python function to merge overlapping intervals. Include time complexity.",
    "A bat and a ball cost $1.10 total. The bat costs $1 more than the ball. Ball price? Answer briefly.",
]

for prompt in PROMPTS:
    print("=" * 80, "\nPROMPT:", prompt[:75])
    for model in MODELS:
        t0 = time.time()
        # Pro models always think; we give room for thinking + answer.
        r = client.models.generate_content(model=model, contents=prompt,
                                           config=gemini_config(_model=model, max_output_tokens=4000))
        dt = time.time() - t0
        u = r.usage_metadata
        thoughts = u.thoughts_token_count or 0          # hidden reasoning tokens (billed as output)
        cost = ""
        if model in PRICES:
            pin, pout = PRICES[model]
            cost = f", ${(u.prompt_token_count * pin + (u.candidates_token_count + thoughts) * pout) / 1e6:.5f}"
        print(f"\n--- {model} ({dt:.1f}s, {u.prompt_token_count} in / {u.candidates_token_count} out / {thoughts} thinking{cost})")
        print((r.text or "")[:500])
