"""
Session 15 - Part 6, Demo 2 - Rewrite a follow-up question into a standalone search query (OpenAI).
"and what about sick days?" means nothing to a vector search without the chat history.

Run: python 03_query_rewrite_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

HISTORY = [{"role": "user", "content": "How many paid leave days do employees get?"},
           {"role": "assistant", "content": "24 days per year [HR_Handbook.pdf p.1]."}]


def rewrite_query(history, question):
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    r = openai_client().responses.create(model=OPENAI_MODEL, max_output_tokens=60, temperature=0, input=(
        f"<conversation>{convo}</conversation>\nFollow-up: {question}\n"
        "Rewrite the follow-up as a standalone search query. Output only the query."))
    return r.output_text.strip()


print(rewrite_query(HISTORY, "and what about sick days?"))
