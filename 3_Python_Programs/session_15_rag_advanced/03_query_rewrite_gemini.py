"""
Session 15 - Part 6, Demo 2 - Rewrite a follow-up question into a standalone search query (Gemini).

"and what about sick days?" means nothing to a vector search without the chat history.
A quick LLM call rewrites it, using the conversation, into a query that works on its own.

Run:      python 03_query_rewrite_gemini.py      (1 request)
Expected: something like "How many sick leave days do employees get?"
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

HISTORY = [{"role": "user", "content": "How many paid leave days do employees get?"},
           {"role": "assistant", "content": "24 days per year [HR_Handbook.pdf p.1]."}]


def rewrite_query(history, question):
    """Turn a follow-up into a self-contained search query using the last few messages."""
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    r = gemini_client().models.generate_content(model=GEMINI_MODEL, config=gemini_config(temperature=0, max_output_tokens=60),
        contents=(f"<conversation>{convo}</conversation>\nFollow-up: {question}\n"
                  "Rewrite the follow-up as a standalone search query. Output only the query."))
    return (r.text or question).strip()        # fall back to the original question


print(rewrite_query(HISTORY, "and what about sick days?"))
