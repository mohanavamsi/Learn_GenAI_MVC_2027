"""
Session 10 - Part 5, Demo 3 - A 3-step prompt chain (Gemini).

Instead of one giant prompt, split the job into small steps and feed each output into the next:
  1. extract the key facts   2. note how to verify them   3. write a short summary post
Each step is simpler, easier to check, and can use a different (cheaper) model.

Run:      python 04_prompt_chain_gemini.py      (3 requests; uses data/article.txt)
Expected: three sections - FACTS, VERIFICATION and a SUMMARY POST under 280 characters.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

client = gemini_client()


def step(prompt, model=GEMINI_MODEL):
    """One link of the chain: one prompt in, one text out."""
    return client.models.generate_content(model=model, contents=prompt,
                                          config=gemini_config(_model=model, max_output_tokens=1500)).text


article = data_path(__file__, "article.txt").read_text(encoding="utf-8")
# STEP 1 -> STEP 2 -> STEP 3: each step receives the previous output inside tags
facts = step(f"<article>{article}</article>\nList the 5 most important factual claims.")
checks = step(f"<claims>{facts}</claims>\nFor each claim, note what evidence would verify it.")
post = step(f"<claims>{facts}</claims>\nWrite a neutral summary under 280 characters.")
for title, out in [("1. FACTS", facts), ("2. VERIFICATION", checks), ("3. SUMMARY POST", post)]:
    print(f"\n===== {title} =====\n{out}")
