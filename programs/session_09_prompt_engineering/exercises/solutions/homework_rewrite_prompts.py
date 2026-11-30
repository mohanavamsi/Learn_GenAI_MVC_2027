"""Session 9 homework - solution: one worked weak -> strong rewrite, run with Gemini."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

WEAK = "Summarize this meeting."
STRONG = """<transcript>
Ravi: Launch moves to 15 Dec because QA found 3 payment bugs. Priya owns the fixes, due 5 Dec.
Anil: Marketing assets are ready. We still need legal approval of the terms page - Anil will chase legal.
</transcript>
Summarize the meeting above for the engineering manager in at most 4 bullets.
Include decisions, owners and deadlines. Exclude small talk."""
client = gemini_client()
for p in (WEAK, STRONG):
    print("\n---", p[:40], "...\n", client.models.generate_content(model=GEMINI_MODEL, contents=p, config=gemini_config(max_output_tokens=300)).text)
