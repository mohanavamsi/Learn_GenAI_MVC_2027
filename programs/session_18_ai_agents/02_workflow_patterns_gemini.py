"""
Session 18 - Part 3 - Workflow patterns (not every problem needs a full agent!).
  routing         : classify, then send to a specialised prompt
  parallelization : run independent reviews at the same time
  evaluator-optimizer : generate -> critique -> improve
(Uses Gemini; swap the call() function for OpenAI - see any *_openai.py file.)

Run: python 02_workflow_patterns_gemini.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from concurrent.futures import ThreadPoolExecutor
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()
call = lambda p: client.models.generate_content(model=GEMINI_MODEL, contents=p, config=gemini_config()).text.strip()

# 1. ROUTING
ticket = "I was charged twice for my subscription"
route = call(f"Classify as billing, technical or other. One word.\n{ticket}").lower()
handlers = {"billing": "You are a billing specialist.", "technical": "You are a support engineer."}
print("ROUTE:", route, "->", call(f"{handlers.get(route, 'You are a helpful agent.')} Reply in 2 sentences to: {ticket}"))

# 2. PARALLELIZATION
code = "def avg(xs): return sum(xs)/len(xs)"
aspects = ["bugs and edge cases", "readability", "security"]
with ThreadPoolExecutor() as ex:
    reviews = list(ex.map(lambda a: call(f"Review this code ONLY for {a}, in 1 sentence:\n{code}"), aspects))
for a, r in zip(aspects, reviews):
    print(f"REVIEW [{a}]: {r}")

# 3. EVALUATOR-OPTIMIZER
draft = call("Write a one-line tagline for an AI course for beginners.")
for i in range(2):
    critique = call(f"Critique this tagline in one sentence (clarity, energy, honesty): {draft}")
    draft = call(f"Improve the tagline using the critique. Output only the tagline.\nTagline: {draft}\nCritique: {critique}")
    print(f"ROUND {i + 1}: {draft}")
