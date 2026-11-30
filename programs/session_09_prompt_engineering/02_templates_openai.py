"""
Session 9 - Part 5, Demo 2 - Reusable prompt templates (OpenAI).

Good prompts are assets: store them as templates (in git!) and fill in the variables.
Documents go FIRST in the prompt, instructions LAST. "Say so if info is missing" reduces guessing.

Run:      python 02_templates_openai.py      (uses data/report.txt)
Expected: 5 bullet points about risks and decisions, written for a CEO.
Try:      change audience= and focus= and run again - the template stays the same.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from string import Template
from common.config import openai_client, OPENAI_MODEL, data_path

# STEP 1: the template - $names are the blanks
SUMMARY = Template("""<document>
$doc
</document>

Summarize the document above for $audience.
Write $n bullet points. Focus on $focus.
If the document doesn't contain enough information, say so.""")

# STEP 2: fill in the blanks for this particular use
prompt = SUMMARY.substitute(
    doc=data_path(__file__, "report.txt").read_text(encoding="utf-8"),
    audience="a busy CEO", n=5, focus="risks and decisions needed",
)
# STEP 3: send it
r = openai_client().responses.create(model=OPENAI_MODEL, input=prompt, max_output_tokens=600)
print(r.output_text)
