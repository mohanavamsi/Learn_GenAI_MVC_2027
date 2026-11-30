"""Session 2 homework - solution: gradient descent with two features."""
import numpy as np

rng = np.random.default_rng(0)
size = rng.uniform(5, 30, 200)
bedrooms = rng.integers(1, 6, 200).astype(float)
price = 3 * size + 10 * bedrooms + 50 + rng.normal(0, 5, 200)

w1, w2, b, lr = 0.0, 0.0, 0.0, 0.001
for step in range(50000):
    error = w1 * size + w2 * bedrooms + b - price
    w1 -= lr * 2 * (error * size).mean()
    w2 -= lr * 2 * (error * bedrooms).mean()
    b -= lr * 2 * error.mean()
print(f"learned: price = {w1:.2f}*size + {w2:.2f}*bedrooms + {b:.2f}   (true: 3, 10, 50)")
