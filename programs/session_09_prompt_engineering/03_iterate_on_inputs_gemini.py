"""
Session 9 - Part 5, Demo 3 - Test a prompt on SEVERAL inputs, not just one (Gemini).

Change one thing in PROMPT at a time, re-run, and check every output for the same problems.
(The OpenAI version is identical apart from the client call - see the other *_openai.py files.)

Run:      python 03_iterate_on_inputs_gemini.py      (5 requests)
Expected: 5 rewritten emails with their word counts. Check: polite? firm? under 60 words?
Try:      add "Keep the order number if there is one." to PROMPT and run again.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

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
client = gemini_client()
# STEP 3: run the SAME prompt on every input and check each output
for e in EMAILS:
    out = client.models.generate_content(model=GEMINI_MODEL, contents=PROMPT.format(email=e),
                                         config=gemini_config(max_output_tokens=200)).text or ""
    print(f"\nIN : {e}\nOUT: {out.strip()}  [{len(out.split())} words]")
