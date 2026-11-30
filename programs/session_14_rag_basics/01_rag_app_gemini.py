"""
Session 14 - Part 5 - Chat with your PDFs (Gemini).

QUERY pipeline: question -> retrieve top chunks -> grounded prompt -> answer with citations.
The indexing pipeline (load, chunk, embed, store) lives in rag_index.py and runs automatically
the first time. Debugging habit: we print WHAT the model saw (the retrieved chunks).

Run:      python 00_make_docs.py   (once)   then   python 01_rag_app_gemini.py   (1 request per question)
Try:      "How many leave days do I get?"  and  "What is the CEO's salary?" (not in the docs)
Expected: a cited answer like [HR_Handbook.pdf p.1]; for the salary: "I couldn't find that in the documents."
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL
from rag_index import retrieve, format_context, SYSTEM

client = gemini_client()


def answer(question):
    hits = retrieve(question)                                        # 1. retrieve
    prompt = f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {question}"   # 2. docs first
    r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt,
                                       config=gemini_config(system_instruction=SYSTEM, temperature=0,
                                                            max_output_tokens=600))   # 3. grounded answer
    return r.text or "", hits


while (q := input("\nAsk your documents (blank to quit): ").strip()):
    text, hits = answer(q)
    print("\n" + text)
    print("\nRetrieved:", [(m["source"], m["page"], round(d, 3)) for _, m, d in hits])
