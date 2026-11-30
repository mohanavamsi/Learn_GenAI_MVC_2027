"""
Session 4 - Bonus - Counting tokens with the Gemini API.
Different models use different tokenizers, so counts differ between providers.

Run: python 03_gemini_token_count.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, GEMINI_MODEL

client = gemini_client()
for text in ["Generative AI is amazing", "నమస్కారం, మీరు ఎలా ఉన్నారు?"]:
    n = client.models.count_tokens(model=GEMINI_MODEL, contents=text).total_tokens
    print(f"{n:3d} Gemini tokens | {text}")
