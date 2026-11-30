"""
Session 15 - Part 6, Demo 3 - Evaluate RAG: retrieval metrics + LLM judge (OpenAI).

Retrieval: recall@k (was the right page retrieved?) and MRR (how high was it ranked?)
Generation: an LLM judge scores correctness and faithfulness (structured output).
Compare the baseline retriever with the reranked one.

Run:      python 04_eval_rag_openai.py      (needs the Session 14 docs)
Expected: one line of metrics for "baseline" and one for "reranked".
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json, pathlib, sys
from statistics import mean
from pydantic import BaseModel
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics"))
from rag_index import retrieve, format_context, SYSTEM
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
TESTS = json.loads(data_path(__file__, "rag_tests.json").read_text(encoding="utf-8"))


class Verdict(BaseModel):
    reason: str
    correct: int        # 1 if it matches the expected answer
    faithful: int       # 1 if every claim is supported by the context


def generate(question, hits):
    return client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, temperature=0, input=(
        f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {question}")).output_text


def judge(t, answer, hits):
    return client.responses.parse(model=OPENAI_MODEL, text_format=Verdict, input=(
        f"<question>{t['question']}</question>\n<expected_answer>{t['expected']}</expected_answer>\n"
        f"<context>{format_context(hits)}</context>\n<answer>{answer}</answer>\n"
        "Explain briefly, then score correct (0/1) and faithful (0/1). For unanswerable questions, "
        "an answer that says the info is not available is correct.")).output_parsed


def evaluate(retriever, label, k=4):
    recall, rr, correct, faithful = [], [], [], []
    for t in TESTS:
        hits = retriever(t["question"])[:k]
        if t.get("source"):
            ranks = [i for i, h in enumerate(hits) if h[1]["source"] == t["source"] and h[1]["page"] == t["page"]]
            recall.append(1 if ranks else 0)
            rr.append(1 / (ranks[0] + 1) if ranks else 0)
        v = judge(t, generate(t["question"], hits), hits)
        correct.append(v.correct); faithful.append(v.faithful)
    print(f"{label:10} recall@{k}={mean(recall):.2f}  MRR={mean(rr):.2f}  correct={mean(correct):.2f}  faithful={mean(faithful):.2f}")


evaluate(retrieve, "baseline")
try:
    sys.path.append(str(pathlib.Path(__file__).resolve().parent))
    from importlib import import_module
    evaluate(import_module("02_rerank").retrieve_reranked, "reranked")
except Exception as e:
    print("reranker skipped:", e)
