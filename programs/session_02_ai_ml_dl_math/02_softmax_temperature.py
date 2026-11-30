"""
Session 2 - Part 3, Idea 2 - Probability, softmax and temperature.

A model outputs raw scores ("logits") for each possible next word.
Softmax turns them into probabilities that add up to 1.
Temperature divides the logits before softmax:
  low temperature  -> sharper distribution (more predictable)
  high temperature -> flatter distribution (more random)
This is EXACTLY the temperature setting you used in Session 1.

Run: python 02_softmax_temperature.py
"""
import numpy as np

logits = np.array([4.0, 2.0, 1.0, 0.5])            # raw scores for 4 candidate words
words = ["Paris", "Lyon", "London", "pizza"]       # "The capital of France is ..."


def softmax(x, temperature=1.0):
    z = np.exp((x - x.max()) / temperature)         # subtract max for numerical stability
    return z / z.sum()


for t in [0.5, 1.0, 2.0]:
    probs = softmax(logits, t)
    print(f"\ntemperature {t}:")
    for w, p in zip(words, probs):
        print(f"  {w:<7} {p:6.3f}  {'#' * int(p * 50)}")   # a little text bar chart

# Sampling: pick words randomly according to the probabilities (what an LLM does).
rng = np.random.default_rng(0)
samples = rng.choice(words, size=10, p=softmax(logits, 1.0))
print("\n10 samples at temperature 1.0:", samples.tolist())
