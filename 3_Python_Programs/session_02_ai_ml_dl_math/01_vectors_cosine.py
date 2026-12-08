"""
Session 2 - Part 3, Idea 1 - Vectors and cosine similarity.

Everything in AI becomes a vector (a list of numbers).
Similar things should have vectors pointing in a similar direction.
Cosine similarity: 1 = same direction, 0 = unrelated, -1 = opposite.

Run: python 01_vectors_cosine.py      (no API key needed)
"""
import numpy as np

# STEP 1: toy 4-dimensional "embeddings" (real ones have hundreds of dimensions).
# Dimensions: [royalty, gender (-1 female .. +1 male), is_person, is_fruit]
# Hand-made for teaching - a real model learns its dimensions by itself.
words = {
    "king":     np.array([0.95,  0.9, 0.3, 0.0]),
    "queen":    np.array([0.95, -0.9, 0.3, 0.0]),
    "prince":   np.array([0.70,  0.8, 0.3, 0.0]),
    "princess": np.array([0.70, -0.8, 0.3, 0.0]),
    "man":      np.array([0.05,  0.9, 0.3, 0.0]),
    "woman":    np.array([0.05, -0.9, 0.3, 0.0]),
    "apple":    np.array([0.00,  0.0, 0.0, 1.0]),
    "orange":   np.array([0.00,  0.0, 0.1, 0.9]),
    "banana":   np.array([0.05,  0.0, 0.0, 0.8]),
}


def cosine(a, b):
    """Dot product divided by the lengths -> only the direction matters."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# STEP 2: compare pairs - expect close to 1, close to 0, and negative
print("STEP 2: pairs")
for a, b, note in [
    ("apple", "orange", "both fruit           -> close to 1"),
    ("king", "prince", "royal males          -> high"),
    ("king", "apple", "nothing in common    -> 0"),
    ("man", "woman", "opposite gender axis -> negative"),
]:
    print(f"  {a:>6} vs {b:<7} cosine = {cosine(words[a], words[b]):+.2f}   ({note})")

# STEP 3: length does not matter, only direction
v = words["king"]
print(f"\nSTEP 3: cosine(king, 2*king) = {cosine(v, 2 * v):.2f}   (twice as long, same direction)")

# STEP 4: the famous analogy  king - man + woman  ~=  queen
target = words["king"] - words["man"] + words["woman"]
candidates = [w for w in words if w not in {"king", "man", "woman"}]
ranked = sorted(candidates, key=lambda w: cosine(target, words[w]), reverse=True)
print("\nSTEP 4: king - man + woman, top 3 matches:")
for w in ranked[:3]:
    print(f"  {w:<9} {cosine(target, words[w]):+.2f}")

# STEP 5 (optional): our hand-written formula matches the library version
try:
    from sklearn.metrics.pairwise import cosine_similarity
    lib = cosine_similarity([words["king"]], [words["prince"]])[0][0]
    print(f"\nSTEP 5: ours = {cosine(words['king'], words['prince']):.4f}, sklearn = {lib:.4f}")
except ImportError:
    print("\nSTEP 5: skipped (pip install scikit-learn to compare with the library)")
