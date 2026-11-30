"""
Session 13 - Semantic search with OpenAI embeddings (instead of a local model).
Store the embedding model name with your vectors - you must re-embed everything if you change it.

Run:      python 04_api_embeddings_openai.py
Expected: each query is matched to the right document, with a similarity score.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import numpy as np
from common.config import openai_client, OPENAI_EMBED_MODEL

client = openai_client()
docs = ["Troubleshooting power issues: check the charger first.", "Reset your password from the login page.",
        "Returns are accepted within 30 days.", "Connect to Wi-Fi from the settings screen."]


def embed(texts):
    """Embed a list of texts and normalise the vectors (so a dot product = cosine similarity)."""
    data = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=texts).data
    v = np.array([d.embedding for d in data])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


doc_vecs = embed(docs)                                   # STEP 1: embed the documents once
for q in ["laptop won't start", "money back please"]:
    scores = doc_vecs @ embed([q])[0]                    # STEP 2: embed the query, compare with every doc
    print(f"{q!r} -> {docs[int(scores.argmax())]}  ({scores.max():.3f})")
