"""
Session 4 - Part 5, Demo 3 - Sentence embeddings and semantic similarity (free, local).

"I forgot my login credentials" matches "How do I reset my password?"
even though they share NO words. That is semantic search - the base of RAG.

Run: python 04_semantic_similarity.py   (downloads a small ~90 MB model the first time)
"""
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")     # small, free, runs on CPU

sentences = [
    "How do I reset my password?",
    "I forgot my login credentials",
    "What's the weather like today?",
    "Steps to change account password",
    "Will it rain tomorrow in Hyderabad?",
]
emb = model.encode(sentences, normalize_embeddings=True)   # STEP 1: text -> vectors
print("Embedding shape:", emb.shape)                        # (5 sentences, 384 numbers each)

scores = util.cos_sim(emb, emb)                             # STEP 2: compare all pairs
for i, s in enumerate(sentences):
    best = int(scores[i].argsort(descending=True)[1])       # [0] is itself, so take [1]
    print(f"{s!r:40} -> {sentences[best]!r} ({scores[i][best]:.2f})")
