"""
Session 10 - Part 5, Demo 3 - A 3-step prompt chain (OpenAI).
Each step is simpler and can be inspected; step 3 uses a cheaper model.

Run:      python 04_prompt_chain_openai.py      (uses data/article.txt)
Expected: three sections - FACTS, VERIFICATION and a SUMMARY POST under 280 characters.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL, OPENAI_SMART_MODEL, data_path

client = openai_client()


def step(prompt, model=OPENAI_SMART_MODEL):
    """One link of the chain: one prompt in, one text out."""
    return client.responses.create(model=model, input=prompt, max_output_tokens=800).output_text


article = data_path(__file__, "article.txt").read_text(encoding="utf-8")
# STEP 1 -> STEP 2 -> STEP 3: each step receives the previous output inside tags
facts = step(f"<article>{article}</article>\nList the 5 most important factual claims.")
checks = step(f"<claims>{facts}</claims>\nFor each claim, note what evidence would verify it.")
post = step(f"<claims>{facts}</claims>\nWrite a neutral summary under 280 characters.", model=OPENAI_MODEL)
for title, out in [("1. FACTS", facts), ("2. VERIFICATION", checks), ("3. SUMMARY POST", post)]:
    print(f"\n===== {title} =====\n{out}")
