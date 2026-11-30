"""
Session 10 - Part 5, Demo 1 - Reasoning ("thinking") models (OpenAI).

Reasoning models think before answering. The "effort" setting trades cost/latency for accuracy.
Reasoning tokens are hidden but BILLED as output tokens - we print how many were used.

Run:      python 02_thinking_openai.py
Expected: a reasoning summary, then the answer: Bala 300, Asha 600, Chitra 400.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_REASONING_MODEL

PUZZLE = ("Three friends split a bill. Asha pays twice what Bala pays. Chitra pays Rs 100 more "
          "than Bala. The total is Rs 1,300. How much does each pay?")

r = openai_client().responses.create(
    model=OPENAI_REASONING_MODEL,
    input=PUZZLE,
    reasoning={"effort": "medium", "summary": "auto"},   # ask for a readable summary of the reasoning
    max_output_tokens=4000,
)
for item in r.output:                                    # output = list of items: reasoning, message...
    if item.type == "reasoning":
        for s in item.summary:
            print("THINKING SUMMARY:\n", s.text[:800], "\n")
print("ANSWER:\n", r.output_text)
print("\nreasoning tokens used:", r.usage.output_tokens_details.reasoning_tokens)
