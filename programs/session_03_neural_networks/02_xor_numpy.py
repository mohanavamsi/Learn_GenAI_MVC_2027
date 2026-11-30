"""
Session 3 - Part 5, Demo 1 - Solve XOR with a 2-layer network in pure NumPy.

XOR cannot be separated by one straight line. A hidden layer bends the boundary.
We write backpropagation by hand (chain rule) so nothing is hidden.

Run: python 02_xor_numpy.py
Expected: predictions close to [0, 1, 1, 0]
Try: change HIDDEN to 2 or 1 - when does it fail?
"""
import numpy as np

HIDDEN = 4
rng = np.random.default_rng(1)    # with seed 0 this tiny net gets stuck in a local minimum - try it!

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

# STEP 1: random initial weights
W1 = rng.normal(0, 1, (2, HIDDEN)); b1 = np.zeros((1, HIDDEN))
W2 = rng.normal(0, 1, (HIDDEN, 1)); b2 = np.zeros((1, 1))
sigmoid = lambda z: 1 / (1 + np.exp(-z))
lr = 1.0

for epoch in range(5000):
    # STEP 2: forward pass
    h = np.tanh(X @ W1 + b1)                 # hidden layer
    out = sigmoid(h @ W2 + b2)               # output layer
    loss = ((out - y) ** 2).mean()

    # STEP 3: backward pass (chain rule, layer by layer, from output to input)
    d_out = 2 * (out - y) / len(X) * out * (1 - out)
    dW2 = h.T @ d_out
    db2 = d_out.sum(0, keepdims=True)
    d_h = d_out @ W2.T * (1 - h ** 2)        # derivative of tanh = 1 - tanh^2
    dW1 = X.T @ d_h
    db1 = d_h.sum(0, keepdims=True)

    # STEP 4: gradient descent update
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2
    if epoch % 1000 == 0:
        print(f"epoch {epoch:4d}  loss {loss:.4f}")

print("Predictions:", out.round(3).ravel(), " (target [0, 1, 1, 0])")
