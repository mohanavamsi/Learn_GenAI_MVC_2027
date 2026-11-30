"""
Session 13 - Semantic search with Gemini embeddings.
Same search as 01_numpy_search.py, but the vectors come from Gemini's embedding model.
task_type tells Gemini whether a text is a DOCUMENT to store or a QUERY to search with;
the two get slightly different vectors, which improves retrieval.
Store the embedding model name with your vectors - change the model and you must re-embed everything.

Run:      python 04_api_embeddings_gemini.py      (3 requests)
Expected: each query is matched to the right document, with a similarity score.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import numpy as np
from google.genai import types
from common.config import gemini_client, GEMINI_EMBED_MODEL

client = gemini_client()
docs = ["Troubleshooting power issues: check the charger first.", "Reset your password from the login page.",
        "Returns are accepted within 30 days.", "Connect to Wi-Fi from the settings screen."]


def embed(texts, task):
    """Embed a list of texts and normalise the vectors (so a dot product = cosine similarity)."""
    res = client.models.embed_content(model=GEMINI_EMBED_MODEL, contents=texts,
                                      config=types.EmbedContentConfig(task_type=task))
    v = np.array([e.values for e in res.embeddings])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


doc_vecs = embed(docs, "RETRIEVAL_DOCUMENT")                 # STEP 1: embed the documents once
for q in ["laptop won't start", "money back please"]:
    scores = doc_vecs @ embed([q], "RETRIEVAL_QUERY")[0]     # STEP 2: embed the query, compare with every doc
    print(f"{q!r} -> {docs[int(scores.argmax())]}  ({scores.max():.3f})")
