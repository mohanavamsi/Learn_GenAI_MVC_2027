"""
Session 2 - Part 4 (35:00-50:00) - Gradient descent from scratch with NumPy.

We teach a model  price = w * size + b  from noisy data.
The loop is the same idea used to train every neural network and LLM:
   predict -> measure loss -> compute gradients -> step downhill -> repeat

Run: python 03_gradient_descent.py
Try this (change LR at the top):
   LR = 0.01     -> loss explodes (overshooting)
   LR = 0.00001  -> learning is painfully slow
"""
import numpy as np
import matplotlib.pyplot as plt

LR = 0.001          # learning rate = step size
STEPS = 5000

# STEP 1: fake data. True rule: price = 3 * size + 50 (+ noise)
rng = np.random.default_rng(42)
size = rng.uniform(5, 30, 100)                      # house size in 100 sq ft
price = 3 * size + 50 + rng.normal(0, 8, 100)       # price in $1000

# STEP 2: start with a bad guess
w, b = 0.0, 0.0
losses = []

for step in range(STEPS):
    pred = w * size + b                 # STEP 3: forward pass (prediction)
    error = pred - price
    loss = (error ** 2).mean()          # STEP 4: Mean Squared Error
    losses.append(loss)

    dw = 2 * (error * size).mean()      # STEP 5: gradients = slope of the loss
    db = 2 * error.mean()

    w -= LR * dw                        # STEP 6: move AGAINST the slope (downhill)
    b -= LR * db

    if step % 1000 == 0:
        print(f"step {step:4d}  loss={loss:9.2f}  w={w:6.3f}  b={b:6.3f}")

print(f"\nLearned: price = {w:.2f} * size + {b:.2f}    (true rule: 3 * size + 50)")
print("Notice b learns slowly - normalizing inputs fixes that (used in every neural net).")

# STEP 7: visualise the fitted line and the falling loss
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(size, price, s=12)
xs = np.linspace(5, 30, 50)
ax[0].plot(xs, w * xs + b, color="orange")
ax[0].set_title("Data and learned line")
ax[1].plot(losses)
ax[1].set_yscale("log")
ax[1].set_title("Loss going down")
plt.tight_layout()
plt.show()
