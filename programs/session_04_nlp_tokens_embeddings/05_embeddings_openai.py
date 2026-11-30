"""
Session 4 - Bonus - Embeddings from the OpenAI API.
Same idea as 04_semantic_similarity.py, but the vectors come from an API model.

Run: python 05_embeddings_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import numpy as np
from common.config import openai_client, OPENAI_EMBED_MODEL

client = openai_client()
sentences = ["How do I reset my password?", "I forgot my login credentials", "What's the weather today?"]

resp = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=sentences)   # one call, many texts
vecs = np.array([d.embedding for d in resp.data])
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)                        # normalise -> dot = cosine
print("vector length:", vecs.shape[1])
print("password vs credentials:", round(float(vecs[0] @ vecs[1]), 3))
print("password vs weather    :", round(float(vecs[0] @ vecs[2]), 3))
