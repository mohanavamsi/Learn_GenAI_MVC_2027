"""
Session 12 - Part 6, Demo 1 - Count tokens BEFORE sending (Gemini).

You pay per token, and every model has a context-window limit. Counting first lets you reject or
trim oversized inputs and estimate the cost. Gemini's count_tokens call is free and does not
generate anything. (The OpenAI version counts locally with tiktoken.)

Run:      python 00_make_manual.py   (once)   then   python 01_count_tokens_gemini.py
Expected: the prompt size in tokens and what it costs to send it once and 10,000 times.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, GEMINI_MODEL, data_path

# STEP 1: build the prompt we are about to send
manual = data_path(__file__, "manual.txt").read_text(encoding="utf-8")
# STEP 2: ask the API how many tokens that is (free)
n = gemini_client().models.count_tokens(model=GEMINI_MODEL,
                                        contents=f"<manual>{manual}</manual>\nHow do I reset the device?").total_tokens
print(f"prompt = {n} tokens")
# STEP 3: tokens x price = cost
PRICE_IN = 0.30     # USD per 1M input tokens - put the current price for your model here
print(f"Cost to send it once: ${n * PRICE_IN / 1e6:.5f};  10,000 times: ${n * PRICE_IN / 1e6 * 10000:.2f}")
