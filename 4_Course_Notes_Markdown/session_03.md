title: Neural Networks from Scratch
module: Module 1 - Foundations

# Session Overview

Every generative model, from GPT to Stable Diffusion, is a neural network. Today we open the box. We'll build a neuron, stack neurons into layers, understand why activation functions matter, and see how backpropagation trains the whole thing. Then we'll code a working neural network in pure NumPy and in PyTorch.

## Learning Objectives

- Explain what an artificial neuron computes
- Understand layers, weights, biases and the forward pass
- Explain why non-linear activation functions are essential
- Understand backpropagation and the training loop
- Build and train a neural network in NumPy, then in PyTorch
- Recognize overfitting and common fixes

## Prerequisites

- Session 2 (vectors, loss, gradient descent)
- `pip install numpy torch scikit-learn matplotlib`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Why a straight line can't solve XOR |
| 05:00 - 15:00 | The neuron | Weighted sum, bias, activation |
| 15:00 - 25:00 | Networks & forward pass | Layers, matrix math, activation functions |
| 25:00 - 35:00 | Training | Loss, backpropagation, optimizers, epochs, batches |
| 35:00 - 50:00 | Hands-on | NumPy network for XOR; PyTorch network on moons dataset |
| 50:00 - 55:00 | Pitfalls | Overfitting, vanishing gradients, fixes |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 4 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Last session we trained a straight line with gradient descent. But here's a problem: the XOR function. Output 1 if exactly one input is 1, otherwise 0. Plot the four points and try to draw ONE straight line that separates the ones from the zeros. You can't. In 1969 this simple fact nearly killed neural network research. Today we'll see how adding a hidden layer solves it, and why that idea scales all the way to ChatGPT.

| x1 | x2 | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

# Part 2 - The Artificial Neuron (05:00 - 15:00)

A neuron takes several inputs, multiplies each by a **weight**, adds them up with a **bias**, and passes the result through an **activation function**.

```
inputs      weights
 x1 ----*w1---\
 x2 ----*w2----+--> z = w1*x1 + w2*x2 + w3*x3 + b --> a = activation(z) --> output
 x3 ----*w3---/
```

- **Weights** say how important each input is (positive = excites, negative = inhibits).
- **Bias** shifts the threshold: how easily the neuron "fires".
- **Activation** adds non-linearity so the network can model curves, not just lines.

> Analogy: a neuron is like you deciding whether to go to a party. Inputs: are friends going, is it raining, is it far. Weights: how much you care about each. Bias: how much of a party person you are by default. Activation: the final yes-or-no-ish decision.

```
import numpy as np

def neuron(x, w, b):
    z = np.dot(w, x) + b
    return 1 / (1 + np.exp(-z))     # sigmoid activation

print(neuron(np.array([1, 0, 1]), np.array([0.8, -0.5, 0.3]), b=-0.2))
```

# Part 3 - Networks and the Forward Pass (15:00 - 25:00)

## Layers

- **Input layer:** the raw features (pixels, token embeddings).
- **Hidden layers:** intermediate neurons that learn useful features.
- **Output layer:** the final prediction (a class, a number, a probability for each next token).

Each layer is a matrix multiplication plus an activation:

```
h1 = activation(X  @ W1 + b1)
h2 = activation(h1 @ W2 + b2)
y  = output_fn  (h2 @ W3 + b3)
```

That's the **forward pass**. GPUs are great at matrix multiplication, which is why they power deep learning.

## Activation functions

| Function | Formula (intuition) | Range | Used in |
|---|---|---|---|
| Sigmoid | Squashes into (0, 1) | 0 to 1 | Binary outputs, old networks |
| Tanh | Squashes into (-1, 1) | -1 to 1 | RNNs (Session 5) |
| ReLU | max(0, z) | 0 to infinity | Default for hidden layers in CNNs/MLPs |
| GELU / SwiGLU | Smooth ReLU variants | ~ -0.17 to infinity | Transformers and LLMs |
| Softmax | Normalizes scores into probabilities | 0 to 1, sums to 1 | Output layer for classification / next token |

!! Key point to stress: without non-linear activations, stacking 100 layers is mathematically the same as ONE linear layer. Non-linearity is what gives depth its power.

## Counting parameters

A layer connecting 784 inputs to 128 neurons has 784 x 128 weights + 128 biases = **100,480 parameters**. A 70-billion-parameter LLM is the same idea at enormous scale.

## Universal approximation

A network with at least one hidden layer and enough neurons can approximate almost any continuous function. Depth (more layers) makes this far more efficient: early layers learn simple features, deeper layers combine them into complex concepts.

# Part 4 - How Networks Learn (25:00 - 35:00)

## The training loop

1. **Forward pass:** compute predictions.
2. **Loss:** compare predictions with the truth.
3. **Backward pass (backpropagation):** compute the gradient of the loss with respect to every weight using the chain rule.
4. **Update:** move every weight a little against its gradient.
5. Repeat over many **batches** and **epochs**.

## Backpropagation in plain English

> Imagine a factory with many stations. The final product comes out wrong. The manager goes backwards station by station asking: "How much did YOUR adjustment contribute to the error?" Each station gets a share of the blame proportional to its influence, and adjusts. That's backpropagation: blame assignment flowing backwards using the chain rule of calculus.

## Training vocabulary

| Term | Meaning |
|---|---|
| Epoch | One full pass over the training data |
| Batch / mini-batch | A small subset of data used for one update step |
| Learning rate | Step size of each update |
| Optimizer | The update rule: SGD, Momentum, **Adam** (the most common), AdamW (used for LLMs) |
| Train / validation / test split | Data to learn from / to tune with / to report final results on |

# Part 5 - Hands-on (35:00 - 50:00)

## Demo 1: Solve XOR with a NumPy network

```
# 3_Python_Programs/session_03_neural_networks/02_xor_numpy.py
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
```

Explain on camera: four hidden neurons let the network bend the decision boundary, something a single line could never do.

## Demo 2: The same idea in PyTorch

PyTorch computes gradients automatically (**autograd**), so we only write the forward pass.

```
# Simplified from 3_Python_Programs/session_03_neural_networks/03_moons_pytorch.py
import torch, torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=1000, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
ytr, yte = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yte, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(2, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(300):
    opt.zero_grad()
    logits = model(Xtr).squeeze()
    loss = loss_fn(logits, ytr)
    loss.backward()          # backpropagation
    opt.step()               # gradient descent update
    if epoch % 50 == 0:
        print(f"epoch {epoch:3d} loss {loss.item():.4f}")

with torch.no_grad():
    acc = ((model(Xte).squeeze() > 0).float() == yte).float().mean()
print(f"Test accuracy: {acc:.2%}")
print("Parameters:", sum(p.numel() for p in model.parameters()))
```

The four lines `zero_grad, forward, backward, step` are the heartbeat of training. **The exact same four lines train LLMs**, just with more data and GPUs.

!! Visual idea for the video: plot the decision boundary every 50 epochs and stitch them into an animation. Watching the boundary curve around the moons is very satisfying for viewers.

# Part 6 - Pitfalls (50:00 - 55:00)

| Problem | Symptom | Fixes |
|---|---|---|
| Overfitting | Train accuracy high, test accuracy low | More data, dropout, weight decay, early stopping, smaller model |
| Underfitting | Both accuracies low | Bigger model, train longer, better features |
| Vanishing gradients | Early layers stop learning in deep nets | ReLU/GELU, residual connections, normalization (used in Transformers) |
| Exploding gradients | Loss becomes NaN | Lower learning rate, gradient clipping |
| Bad initialization | Training stuck from the start | Use standard init (Xavier / He); frameworks do this by default |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- A neuron = weighted sum + bias + activation.
- Networks are stacks of matrix multiplications with non-linearities in between.
- Training = forward pass, loss, backpropagation, update, repeated.
- PyTorch's autograd computes gradients for you.
- Residual connections and normalization, which fix vanishing gradients, will reappear in Transformers.

## Quiz

1. What three things does a neuron compute?
2. Why can't a network without activation functions solve XOR?
3. What does backpropagation compute?
4. Name the four lines of a PyTorch training step.
5. Train accuracy 99%, test accuracy 70%: what's happening?

### Answers

1. A weighted sum of inputs, plus a bias, passed through an activation function.
2. Without non-linearity the whole network collapses into a single linear function, which can only draw straight boundaries.
3. The gradient of the loss with respect to every weight, using the chain rule.
4. `optimizer.zero_grad()`, `forward/loss`, `loss.backward()`, `optimizer.step()`.
5. Overfitting.

## Homework

1. Change the XOR network to 2 hidden neurons, then 1. When does it fail?
2. In the moons demo, add `nn.Dropout(0.2)` and compare test accuracy.
3. Count by hand the parameters of `nn.Linear(2,32) -> nn.Linear(32,32) -> nn.Linear(32,1)` and check against the code.

## Next session

> Networks need numbers, but language is words. In Session 4 we learn how text becomes numbers: tokenization, vocabularies and embeddings, the first step of every LLM. See you on MVC!
