"""
Session 10 - Part 5, Demo 1 - Thinking ("reasoning") with Gemini.

Thinking models reason step by step before answering, which helps with maths and logic.
  thinking_budget  = how many tokens the model may spend thinking (more = slower, costlier, often better)
  include_thoughts = True returns a readable SUMMARY of the thoughts as extra parts
Thinking tokens are hidden but BILLED as output tokens - we print how many were used.
(Elsewhere in the course gemini_config() switches thinking OFF to keep short demos fast.)

Run:      python 02_thinking_gemini.py      (1 request)
Expected: a thinking summary, then the answer: Bala 300, Asha 600, Chitra 400.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL

PUZZLE = ("Three friends split a bill. Asha pays twice what Bala pays. Chitra pays Rs 100 more "
          "than Bala. The total is Rs 1,300. How much does each pay?")

# STEP 1: switch thinking ON with a budget, and ask for a summary of the thoughts
r = gemini_client().models.generate_content(
    model=GEMINI_MODEL,
    contents=PUZZLE,
    config=gemini_config(thinking_config=types.ThinkingConfig(thinking_budget=2048, include_thoughts=True)),
)
# STEP 2: the reply has several parts - thought summaries are flagged with part.thought
for part in r.candidates[0].content.parts:
    if part.thought:                                   # thought-summary parts are flagged
        print("THINKING SUMMARY:\n", part.text[:800], "\n")
    elif part.text:
        print("ANSWER:\n", part.text)
print("\nthinking tokens used:", r.usage_metadata.thoughts_token_count)
