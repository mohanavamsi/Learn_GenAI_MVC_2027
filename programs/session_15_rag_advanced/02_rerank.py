"""
Session 15 - Part 6, Demo 1 - Reranking with a cross-encoder.

Retrieve broadly (top 20, fast bi-encoder) -> rerank precisely (cross-encoder reads query + chunk together)
-> keep the best 4 for the LLM.

Run: python 02_rerank.py      (uses the Session 14 index; no API key needed)
"""
import pathlib, sys
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics"))
from sentence_transformers import CrossEncoder
from rag_index import collection, build_index

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def retrieve_reranked(question, k_initial=20, k_final=4):
    if collection.count() == 0:
        build_index()
    r = collection.query(query_texts=[question], n_results=min(k_initial, collection.count()))
    cands = list(zip(r["documents"][0], r["metadatas"][0]))
    scores = reranker.predict([(question, text) for text, _ in cands])     # score each (query, chunk) pair
    ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
    return [(text, meta, float(s)) for s, (text, meta) in ranked[:k_final]]


if __name__ == "__main__":
    for t, m, s in retrieve_reranked("Can I carry unused holidays into next year?"):
        print(f"{s:6.2f}  {m['source']} p.{m['page']}  {t[:90]!r}")
