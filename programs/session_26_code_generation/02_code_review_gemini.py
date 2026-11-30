"""
Session 26 - Part 6 - Ask the model for a SECURITY review of code (Gemini).

data/vulnerable_app.py is DELIBERATELY insecure (never run it on a real server).
You own the code: AI review is a second pair of eyes, not a replacement for yours.

Run:      python 02_code_review_gemini.py      (1 request)
Expected: a list of vulnerabilities (e.g. SQL injection, hard-coded secret) with severity and fixes.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

code = data_path(__file__, "vulnerable_app.py").read_text(encoding="utf-8")   # the code goes in tags, the task after it
r = gemini_client().models.generate_content(model=GEMINI_MODEL, config=gemini_config(), contents=(
    f"<code>\n{code}\n</code>\nReview this code for security vulnerabilities. For each: line, issue, "
    "severity (high/medium/low), and a fixed version of the line."))
print(r.text)
