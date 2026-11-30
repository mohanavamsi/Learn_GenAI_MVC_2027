"""
Session 16 homework - solution: compare plain Python, LangChain and LlamaIndex.

Part 1 (this program, free): measures what you can measure automatically -
  * lines of code each version needs
  * what the plain-Python retriever finds for the 5 questions (the same chunks feed every version)
Part 2 (you): run the three apps on the same 5 questions and fill in the table at the bottom.

Run: python homework_compare.py      (no API key needed)

Typical findings:
  plain Python : most lines, full control, easiest to debug (you wrote every step)
  LangChain    : fewer lines, many integrations, streaming for free; learn LCEL to debug it
  LlamaIndex   : fewest lines, best defaults for document RAG; less visible control
Answers are usually the same when chunking, embeddings and prompts match - the framework is plumbing.
"""
import pathlib, sys

PROGRAMS = pathlib.Path(__file__).resolve().parents[3]          # the 3_Python_Programs folder
sys.path.append(str(PROGRAMS / "session_14_rag_basics"))
from rag_index import retrieve                        # the plain-Python retriever from Session 14

QUESTIONS = ["How many leave days do employees get?", "How long is the warranty?",
             "Can I work from home on Fridays?", "How do I reset the headphones?", "What is the CEO's salary?"]
VERSIONS = {
    "plain Python": [PROGRAMS / "session_14_rag_basics" / "rag_index.py", PROGRAMS / "session_14_rag_basics" / "01_rag_app_gemini.py"],
    "LangChain": [PROGRAMS / "session_16_frameworks" / "01_rag_langchain_gemini.py"],
    "LlamaIndex": [PROGRAMS / "session_16_frameworks" / "02_rag_llamaindex_gemini.py"],
}


def code_lines(path):
    """Count real code lines: skip blank lines, comments and the docstring."""
    lines, in_doc = 0, False
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith('"""'):
            in_doc = not in_doc if s.count('"""') == 1 else in_doc
            continue
        if in_doc or not s or s.startswith("#"):
            continue
        lines += 1
    return lines


print("STEP 1: lines of code (without comments and docstrings)")
for name, files in VERSIONS.items():
    print(f"  {name:13} {sum(code_lines(f) for f in files):4} lines")

print("\nSTEP 2: what the retriever finds (the LLM can only answer from these chunks)")
for q in QUESTIONS:
    hits = retrieve(q, k=2)
    print(f"  {q}\n      -> " + " | ".join(f"{m['source']} p.{m['page']} ({d:.2f})" for _, m, d in hits))

print("""
STEP 3 (you): run each app with the same questions and fill in this table:
  question                         | plain Python | LangChain | LlamaIndex
  How many leave days...           |              |           |
  ...
Last question (CEO salary) is NOT in the documents: a good app says it doesn't know.""")
