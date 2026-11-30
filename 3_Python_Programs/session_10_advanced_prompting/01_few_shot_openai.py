"""
Session 10 - Part 2 - Few-shot classification (OpenAI).

Examples SHOW the model the labels and format. Keep them diverse and balanced,
and wrap them in <example> tags.

temperature=0 makes the label choice stable from run to run.

Run:      python 01_few_shot_openai.py
Expected: billing, account, technical, other - one label per ticket.
Try:      add a 5th label (e.g. "delivery") with one example, and a delivery ticket.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

# STEP 1: instructions + one example per label + the new ticket at the end
FEW_SHOT = """Classify each support ticket into exactly one of: billing, technical, account, other.
Reply with the label only.

<examples>
<example><ticket>I was charged twice this month</ticket><label>billing</label></example>
<example><ticket>The app crashes when I upload a photo</ticket><label>technical</label></example>
<example><ticket>How do I change my registered email?</ticket><label>account</label></example>
<example><ticket>Do you have a store in Hyderabad?</ticket><label>other</label></example>
</examples>

<ticket>{ticket}</ticket>"""

# STEP 2: classify new tickets the model has never seen
TICKETS = ["My card got declined but money was deducted", "Password reset link never arrives",
           "Video keeps buffering on Wi-Fi", "Are you hiring interns?"]
client = openai_client()
for t in TICKETS:
    r = client.responses.create(model=OPENAI_MODEL, input=FEW_SHOT.format(ticket=t), temperature=0, max_output_tokens=10)
    print(f"{r.output_text.strip():10} <- {t}")
