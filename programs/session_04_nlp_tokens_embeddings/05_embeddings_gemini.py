"""
Session 4 - Bonus - Embeddings from the Gemini API.

Same idea as 04_semantic_similarity.py, but the vectors come from Google's embedding model.
An embedding turns text into a list of numbers; texts with similar MEANING get vectors
that point in a similar direction (high cosine similarity), even with no shared words.

Run:      python 05_embeddings_gemini.py      (1 request)
Expected: "password vs credentials" scores clearly higher than "password vs weather".
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import numpy as np
from common.config import gemini_client, GEMINI_EMBED_MODEL

client = gemini_client()
sentences = ["How do I reset my password?", "I forgot my login credentials", "What's the weather today?"]

# STEP 1: one call embeds all three sentences
resp = client.models.embed_content(model=GEMINI_EMBED_MODEL, contents=sentences)
vecs = np.array([e.values for e in resp.embeddings])

# STEP 2: normalise each vector to length 1, so a dot product = cosine similarity
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
print("vector length:", vecs.shape[1])

# STEP 3: compare meanings
print("password vs credentials:", round(float(vecs[0] @ vecs[1]), 3))
print("password vs weather    :", round(float(vecs[0] @ vecs[2]), 3))
