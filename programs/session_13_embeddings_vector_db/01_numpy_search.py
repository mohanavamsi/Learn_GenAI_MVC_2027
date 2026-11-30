"""
Session 13 - Part 5, Demo 1 - Semantic search with NumPy (local embeddings, free).

Brute-force search: compare the query vector with EVERY document vector.
Perfect accuracy; fine up to ~100K vectors. Vector databases use ANN indexes (HNSW) to go faster.

Run: python 01_numpy_search.py
"""
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
docs = [
    "Troubleshooting power issues: if your laptop does not start, check the charger.",
    "How to reset your account password from the login page.",
    "Our refund policy allows returns within 30 days of purchase.",
    "Connecting to Wi-Fi: open settings and select your network.",
    "Battery care: avoid keeping the device at 100% charge all the time.",
]
doc_vecs = model.encode(docs, normalize_embeddings=True)          # STEP 1: embed documents once


def search(query, k=2):
    q = model.encode([query], normalize_embeddings=True)[0]       # STEP 2: embed the query (SAME model!)
    scores = doc_vecs @ q                                         # STEP 3: cosine similarity
    top = np.argsort(-scores)[:k]                                 # STEP 4: highest scores first
    return [(round(float(scores[i]), 3), docs[i]) for i in top]


for q in ["my laptop won't turn on", "I want my money back", "internet not working"]:
    print(f"\n{q!r}")
    for score, doc in search(q):
        print(f"   {score}  {doc}")
