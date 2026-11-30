"""
Session 1 - Part 5 (35:00-50:00) - Your first LLM call with OpenAI.

What this shows:
  * How to create a client and send one prompt.
  * How to read the answer and the token usage (tokens = what you pay for).

Run:      python 01_first_call_openai.py
Expected: a 3-sentence kid-friendly explanation + token counts.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

# STEP 1: create the client. It reads OPENAI_API_KEY from 3_Python_Programs/.env
client = openai_client()

# STEP 2: send a request. "input" is our prompt, "max_output_tokens" caps the reply length.
response = client.responses.create(
    model=OPENAI_MODEL,
    input="Explain Generative AI to a 10-year-old in 3 sentences.",
    max_output_tokens=300,
)

# STEP 3: print the generated text. output_text joins all text pieces of the reply.
print(response.output_text)

# STEP 4: tokens are how usage is measured and billed.
print("\nTokens used:", response.usage.input_tokens, "in /", response.usage.output_tokens, "out")
