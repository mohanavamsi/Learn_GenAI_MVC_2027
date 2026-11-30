"""
Session 18 - Part 3 - Workflow patterns: not every problem needs a full agent! (Gemini)

Three patterns where YOUR code decides the steps (the model only fills them in):
  1. routing             : classify the input, then send it to a specialised prompt
  2. parallelization     : run independent checks at the same time, then combine
  3. evaluator-optimizer : generate -> critique -> improve, in a loop
Start with these. Reach for an agent (01_research_agent_*.py) only when the steps can't be known in advance.

Run:      python 02_workflow_patterns_gemini.py      (about 9 requests)
Expected: a routed reply, three one-line code reviews, then a tagline improved over 2 rounds.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import re
from concurrent.futures import ThreadPoolExecutor
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()


def call(prompt):
    """One model call -> plain text."""
    r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt, config=gemini_config())
    return (r.text or "").strip()


# 1. ROUTING: a cheap classification decides which specialist prompt handles the ticket
ticket = "I was charged twice for my subscription"
route = re.sub(r"[^a-z]", "", call(f"Classify as billing, technical or other. One word.\n{ticket}").lower())
handlers = {"billing": "You are a billing specialist.", "technical": "You are a support engineer."}
print("ROUTE:", route, "->", call(f"{handlers.get(route, 'You are a helpful agent.')} Reply in 2 sentences to: {ticket}"))

# 2. PARALLELIZATION: independent reviews run at the same time (faster than one after another)
code = "def avg(xs): return sum(xs)/len(xs)"
aspects = ["bugs and edge cases", "readability", "security"]
with ThreadPoolExecutor() as ex:
    reviews = list(ex.map(lambda a: call(f"Review this code ONLY for {a}, in 1 sentence:\n{code}"), aspects))
for a, r in zip(aspects, reviews):
    print(f"REVIEW [{a}]: {r}")

# 3. EVALUATOR-OPTIMIZER: one call writes, another critiques, a third improves - repeat
draft = call("Write a one-line tagline for an AI course for beginners.")
for i in range(2):
    critique = call(f"Critique this tagline in one sentence (clarity, energy, honesty): {draft}")
    draft = call(f"Improve the tagline using the critique. Output only the tagline.\nTagline: {draft}\nCritique: {critique}")
    print(f"ROUND {i + 1}: {draft}")
