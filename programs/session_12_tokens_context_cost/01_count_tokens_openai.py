"""
Session 12 - Part 6, Demo 1 - Count tokens BEFORE sending (OpenAI models use the o200k tokenizer).
Reject or trim oversized inputs before you pay for them.

Run: python 01_count_tokens_openai.py     (no API call needed - tiktoken counts locally)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import tiktoken
from common.config import data_path

enc = tiktoken.get_encoding("o200k_base")
manual = data_path(__file__, "manual.txt").read_text(encoding="utf-8")
n = len(enc.encode(manual))
print(f"manual.txt = {n} tokens")

BUDGET = 3000
if n > BUDGET:
    trimmed = enc.decode(enc.encode(manual)[:BUDGET])      # keep the first BUDGET tokens
    print(f"Over budget - trimmed to {len(enc.encode(trimmed))} tokens")

PRICE_IN = 0.40     # USD per 1M input tokens - put the current price for your model here
print(f"Cost to send it once: ${n * PRICE_IN / 1e6:.5f};  10,000 times: ${n * PRICE_IN / 1e6 * 10000:.2f}")
