"""
Session 9 - Part 5, Demo 1 - Bad prompt vs good prompt (Gemini).

The SAME model gives a much better answer when the prompt has:
  * a role (system instruction)    * the facts it needs (context)
  * the audience                   * clear requirements: format and length
  * XML-style tags that separate data from instructions

Run:      python 01_prompt_makeover_gemini.py      (2 requests)
Expected: the bad prompt gives a generic description; the good one follows every requirement.
Try:      remove one block (e.g. <audience>) from GOOD and see what changes.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()


def ask(prompt, system=None):
    """Send one prompt (with an optional system instruction) and return the text."""
    r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt,
                                       config=gemini_config(system_instruction=system, max_output_tokens=700))
    return r.text


# STEP 1: a vague prompt - the model has to guess everything
BAD = "Write a product description for headphones."

# STEP 2: the same request with a role, context, audience and requirements
GOOD_SYSTEM = "You are an e-commerce copywriter for a premium Indian electronics store."
GOOD = """Write a product description for the listing below.

<product>
Name: MVC SoundPro X2
Type: Wireless over-ear headphones
Features: 40-hour battery, active noise cancellation, 250 g, USB-C fast charging
Price: Rs 7,999
</product>

<audience>College students and young professionals who commute daily.</audience>

<requirements>
- Headline under 10 words
- 3 benefit-focused bullet points (benefits, not just specs)
- A closing line that creates urgency without fake claims
- Total under 120 words
</requirements>"""

# STEP 3: compare the two answers
print("=== BAD PROMPT ===\n", ask(BAD))
print("\n=== GOOD PROMPT ===\n", ask(GOOD, GOOD_SYSTEM))
