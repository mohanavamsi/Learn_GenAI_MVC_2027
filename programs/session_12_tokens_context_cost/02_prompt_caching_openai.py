"""
Session 12 - Part 6, Demo 2 - Prompt caching (OpenAI does it AUTOMATICALLY).

Prompts over ~1,024 tokens that start with the same prefix get a cache hit:
cheaper and faster input. RULE: static content first (manual), dynamic content last (question).
We print cached_tokens for 3 questions - the 2nd and 3rd should show a hit.

Run: python 02_prompt_caching_openai.py      (run 00_make_manual.py first)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import time
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
manual = data_path(__file__, "manual.txt").read_text(encoding="utf-8")
SYSTEM = "You answer questions using only the manual.\n<manual>\n" + manual + "\n</manual>"   # identical every call


def ask(question):
    t0 = time.time()
    r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=question, max_output_tokens=200)
    u = r.usage
    print(f"{time.time() - t0:5.2f}s | input={u.input_tokens} cached={u.input_tokens_details.cached_tokens} | {question}")
    return r.output_text


print(ask("How do I reset the device?"))
ask("What is the warranty period?")
ask("How long does charging take?")
