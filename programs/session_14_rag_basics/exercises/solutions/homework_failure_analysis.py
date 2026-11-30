"""Session 14 homework - solution: automatically label retrieval vs generation problems.

For each question we know the answer text. If that text is NOT in the retrieved chunks,
the problem is retrieval (Session 15 fixes it). If it IS there but the answer is wrong,
the problem is the prompt / generation step.

Run: python homework_failure_analysis.py      (no API key needed)
"""
import pathlib, sys
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))    # the session_14 folder, where rag_index.py lives
from rag_index import retrieve

TESTS = [("How many paid leave days do employees get?", "24 days"),
         ("How long is the warranty?", "18 months"),
         ("What is the meal allowance when travelling?", "1,200")]
for q, must in TESTS:
    hits = retrieve(q)
    found = any(must in t for t, _, _ in hits)
    print(f"{'OK  ' if found else 'MISS'} retrieval | {q}")
print("If retrieval is OK but the answer is wrong, the problem is in the prompt/generation step.")
