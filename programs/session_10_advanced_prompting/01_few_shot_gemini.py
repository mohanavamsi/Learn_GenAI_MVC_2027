"""
Session 10 - Part 2 - Few-shot classification (Gemini).

Examples SHOW the model the labels and the exact output format. Keep them diverse and
balanced (one per label here), and wrap them in <example> tags so they are clearly examples.
temperature=0 makes the label choice stable from run to run.

Run:      python 01_few_shot_gemini.py      (4 requests)
Expected: billing, account, technical, other - one label per ticket.
Try:      add a 5th label (e.g. "delivery") with one example, and a delivery ticket.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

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
client = gemini_client()
for t in TICKETS:
    r = client.models.generate_content(model=GEMINI_MODEL, contents=FEW_SHOT.format(ticket=t),
                                       config=gemini_config(temperature=0, max_output_tokens=10))
    print(f"{(r.text or '').strip():10} <- {t}")
