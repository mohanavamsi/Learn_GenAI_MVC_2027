"""
Session 2 - Part 3, Idea 1 - Vectors and cosine similarity.

Everything in AI becomes a vector (a list of numbers).
Similar things should have vectors pointing in a similar direction.
Cosine similarity: 1 = same direction, 0 = unrelated, -1 = opposite.

Run: python 01_vectors_cosine.py      (no API key needed)
"""
import numpy as np

# STEP 1: toy 3-dimensional "embeddings" (real ones have hundreds of dimensions).
# Think of the dimensions as [royalty, masculinity, femininity] - hand-made for teaching.
words = {
    "king":  np.array([0.9, 0.8, 0.1]),
    "queen": np.array([0.9, 0.1, 0.8]),
    "man":   np.array([0.1, 0.9, 0.1]),
    "woman": np.array([0.1, 0.1, 0.9]),
    "apple": np.array([0.0, 0.3, 0.3]),
}


def cosine(a, b):
    """Dot product divided by the lengths -> only the direction matters."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# STEP 2: compare pairs
for a, b in [("king", "queen"), ("king", "man"), ("king", "apple"), ("queen", "woman")]:
    print(f"{a:>6} vs {b:<6} cosine = {cosine(words[a], words[b]):.2f}")

# STEP 3: the famous analogy  king - man + woman  ~=  queen
target = words["king"] - words["man"] + words["woman"]
best = max((w for w in words if w not in {"king", "man", "woman"}),
           key=lambda w: cosine(target, words[w]))
print("\nking - man + woman is closest to:", best)
