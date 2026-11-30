"""
Session 14 - Part 5 - Chat with your PDFs (OpenAI).

QUERY pipeline: question -> retrieve top chunks -> grounded prompt -> answer with citations.
Debugging habit: we print WHAT the model saw (the retrieved chunks).

Run: python 00_make_docs.py   (once)   then   python 01_rag_app_openai.py
Try: "How many leave days do I get?"  and  "What is the CEO's salary?" (not in the docs)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL
from rag_index import retrieve, format_context, SYSTEM

client = openai_client()


def answer(question):
    hits = retrieve(question)                                        # 1. retrieve
    prompt = f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {question}"   # 2. docs first
    r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=prompt,
                                temperature=0, max_output_tokens=600)            # 3. grounded answer
    return r.output_text, hits


while (q := input("\nAsk your documents (blank to quit): ").strip()):
    text, hits = answer(q)
    print("\n" + text)
    print("\nRetrieved:", [(m["source"], m["page"], round(d, 3)) for _, m, d in hits])
