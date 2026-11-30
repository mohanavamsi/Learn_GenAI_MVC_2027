"""
Session 2 homework: extend gradient descent to TWO features (size and bedrooms).

Model: price = w1 * size + w2 * bedrooms + b
TODO:
  1. Create a bedrooms array (e.g. random integers 1-5).
  2. Make price depend on both: 3*size + 10*bedrooms + 50 + noise.
  3. Add gradient dw2 and update w2 inside the loop.
  4. Print the learned w1, w2, b.
"""
import numpy as np

rng = np.random.default_rng(0)
size = rng.uniform(5, 30, 200)
# TODO: bedrooms = ...
# TODO: price = ...

w1, w2, b, lr = 0.0, 0.0, 0.0, 0.001
# TODO: training loop
