"""
Session 9 - Part 5, Demo 3 - Test a prompt on SEVERAL inputs, not just one (OpenAI).

A prompt that works on one example can fail on the next. Professionals keep a small set of
realistic inputs, change ONE thing in the prompt at a time, and re-check every output.

Run:      python 03_iterate_on_inputs_openai.py
Expected: 5 rewritten emails with their word counts. Check: polite? firm? under 60 words?
Try:      add "Keep the order number if there is one." to PROMPT and run again.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

# STEP 1: the prompt under test
PROMPT = """Rewrite the customer email below to be polite but firm. Keep it under 60 words.
<email>{email}</email>"""

# STEP 2: several realistic inputs, including messy ones
EMAILS = [
    "your app is garbage, refund me NOW",
    "Hi, I paid twice for the same order #4432. pls fix",
    "why is delivery taking 3 weeks?? i needed it for my sisters wedding",
    "ok so the product is fine but your support never replies",
    "I want to cancel. Do it today.",
]
client = openai_client()
# STEP 3: run the SAME prompt on every input and check each output
for e in EMAILS:
    out = client.responses.create(model=OPENAI_MODEL, input=PROMPT.format(email=e), max_output_tokens=200).output_text
    print(f"\nIN : {e}\nOUT: {out.strip()}  [{len(out.split())} words]")
