"""
Session 27 - Part 4 - Pairwise judging with position-bias control (Gemini).
Ask "A or B?" in BOTH orders; only a consistent winner counts.
(OpenAI version: replace ask() with client.responses.create - see 01_eval_harness_openai.py.)

Run:      python 02_pairwise_judge_gemini.py      (2 requests)
Expected: both orders pick the same reply -> a clear winner (A).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()
ask = lambda p: (client.models.generate_content(model=GEMINI_MODEL, contents=p,
                 config=gemini_config(temperature=0, max_output_tokens=5)).text or "").strip().upper()[:1]
Q = "My order is late. What can I do?"
A = "Sorry for the delay! Share your order ID and I'll check the status and offer a refund if it's over 7 days late."
B = "Orders are sometimes late. Please wait."


def judge(first, second):
    return ask(f"Question: {Q}\n<A>{first}</A>\n<B>{second}</B>\nWhich reply is more helpful? Answer A or B.")


v1, v2 = judge(A, B), judge(B, A)
winner = "A" if (v1, v2) == ("A", "B") else "B" if (v1, v2) == ("B", "A") else "inconsistent (position bias!)"
print(f"order 1 -> {v1}, order 2 -> {v2}  => winner: {winner}")
