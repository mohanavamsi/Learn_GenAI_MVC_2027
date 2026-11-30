"""
Session 1 - Part 5 - Temperature demo (OpenAI).

Temperature controls randomness:
  0.0 -> focused, almost the same answer every time
  1.0 -> creative, varied answers
We ask the same question 3 times at each temperature and compare.

Run: python 02_temperature_openai.py
Notice: at 0.0 the runs look alike; at 1.0 they differ a lot.
Generation = sampling from a probability distribution (Session 2 explains why).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
prompt = "Give me a one-line slogan for a coffee shop run by robots."

for temp in [0.0, 0.5, 1.0]:                 # STEP 1: loop over temperatures
    print(f"\n--- temperature = {temp} ---")
    for run in range(3):                      # STEP 2: same prompt 3 times
        r = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=temp,                 # STEP 3: the setting we are studying
            max_output_tokens=60,
        )
        print(f"  run {run + 1}: {r.output_text.strip()}")
