"""
Session 13 - Part 5, Demo 3 - Hybrid search: BM25 keywords + vectors, merged with Reciprocal Rank Fusion.

Vectors understand meaning but can miss exact codes like "XR-2291". BM25 catches exact terms.
RRF score for each document = sum over both rankings of 1 / (c + rank).

Run: python 03_hybrid_search.py
"""
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

docs = [
    "Error code XR-2291 means the battery firmware needs an update.",
    "If the device will not power on, charge it for 30 minutes.",
    "Refunds are processed within 30 days of a return request.",
    "Firmware updates are installed from the settings menu.",
]
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_vecs = model.encode(docs, normalize_embeddings=True)
bm25 = BM25Okapi([d.lower().split() for d in docs])                  # keyword index


def hybrid(query, k=3, c=60):
    kw_rank = np.argsort(-bm25.get_scores(query.lower().split()))     # ranking 1: keywords
    vec_rank = np.argsort(-(doc_vecs @ model.encode([query], normalize_embeddings=True)[0]))  # ranking 2: meaning
    scores = {}
    for ranking in (kw_rank, vec_rank):
        for r, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0) + 1 / (c + r + 1)        # Reciprocal Rank Fusion
    return [docs[i] for i in sorted(scores, key=scores.get, reverse=True)[:k]]


for q in ["what does XR-2291 mean", "my gadget won't switch on"]:
    print(f"\n{q!r}")
    for d in hybrid(q):
        print("   ", d)
