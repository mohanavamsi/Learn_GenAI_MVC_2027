"""
Session 22 - Part 3 - The reward-model maths in 10 lines (no GPU).
Bradley-Terry: P(A preferred over B) = sigmoid(reward(A) - reward(B))
The reward model is trained so preferred answers get higher scores.

Run: python 03_bradley_terry.py
"""
import math

sigmoid = lambda x: 1 / (1 + math.exp(-x))
for ra, rb in [(2.0, 1.0), (2.0, 2.0), (0.5, 3.0)]:
    print(f"reward A={ra}, B={rb}  ->  P(A preferred) = {sigmoid(ra - rb):.2f}")
