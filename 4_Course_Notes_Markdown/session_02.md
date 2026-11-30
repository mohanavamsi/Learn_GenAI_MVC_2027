title: AI vs ML vs Deep Learning vs GenAI & the Core Math Intuition
module: Module 1 - Foundations

# Session Overview

In Session 1 we saw *what* Generative AI can do. Today we place it on the map: how it relates to Artificial Intelligence, Machine Learning and Deep Learning. Then we build the four pieces of math intuition that every later session depends on: **vectors, probability, functions and gradient descent**. No heavy formulas, just pictures, analogies and a few lines of Python.

## Learning Objectives

- Explain the nested relationship AI > ML > DL > GenAI
- Distinguish supervised, unsupervised, self-supervised and reinforcement learning
- Understand vectors and similarity as the language of AI
- Understand probability distributions and sampling
- Understand loss functions and how gradient descent "learns"
- Train a tiny model from scratch with NumPy

## Prerequisites

- Session 1
- Python basics; `pip install numpy matplotlib scikit-learn`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | "Is a calculator AI?" debate |
| 05:00 - 17:00 | The AI family tree | AI, ML, DL, GenAI; types of learning |
| 17:00 - 35:00 | Math intuition | Vectors, probability, functions & loss, gradient descent |
| 35:00 - 50:00 | Hands-on | Linear regression with gradient descent in NumPy |
| 50:00 - 55:00 | Use cases & pitfalls | Picking the right tool for the job |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 3 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Quick question to start: is a calculator AI? What about a spam filter? A chess engine? ChatGPT? People use the word "AI" for all of these, and it causes a lot of confusion. Today we'll sort it out once and for all. Then we'll learn the four math ideas that power every model in this course. I promise: no scary equations, just intuition.

# Part 2 - The AI Family Tree (05:00 - 17:00)

## The nested circles

Think of four circles, each inside the previous one:

```
+-----------------------------------------------------------+
| ARTIFICIAL INTELLIGENCE  - machines doing "smart" tasks   |
|   +---------------------------------------------------+   |
|   | MACHINE LEARNING - learning patterns from data    |   |
|   |   +-------------------------------------------+   |   |
|   |   | DEEP LEARNING - many-layered neural nets  |   |   |
|   |   |   +-----------------------------------+   |   |   |
|   |   |   | GENERATIVE AI - creating content  |   |   |   |
|   |   |   +-----------------------------------+   |   |   |
|   |   +-------------------------------------------+   |   |
|   +---------------------------------------------------+   |
+-----------------------------------------------------------+
```

| Layer | Definition | Example |
|---|---|---|
| Artificial Intelligence | Any technique that lets computers perform tasks we associate with intelligence | Chess engine with hand-written rules, route planner |
| Machine Learning | Systems that **learn rules from data** instead of being explicitly programmed | Spam filter trained on labeled emails |
| Deep Learning | ML using **neural networks with many layers** that learn features automatically | Face recognition, speech-to-text |
| Generative AI | Deep learning models that **generate new content** | Claude, Stable Diffusion, Suno |

> So: a calculator follows fixed rules and doesn't learn, so most people wouldn't call it AI. A rules-based chess engine is classic AI but not ML. A spam filter is ML. Face unlock on your phone is deep learning. And ChatGPT is generative AI, which is also deep learning, ML and AI all at once.

## Traditional programming vs Machine Learning

```
Traditional programming:   Rules + Data  ---> Answers
Machine learning:          Data + Answers ---> Rules (a model)
```

In traditional programming you write `if email contains "free money": spam`. In ML you show the computer 100,000 emails labeled spam or not spam and it *figures out the rules itself*.

## Types of learning

| Type | Data | Goal | Example |
|---|---|---|---|
| Supervised | Inputs **with labels** | Predict the label | House price from size; cat vs dog |
| Unsupervised | Inputs **without labels** | Find structure | Customer segmentation, clustering |
| Self-supervised | Raw data; labels created from the data itself | Predict hidden parts | **LLM pretraining**: predict the next word |
| Reinforcement learning | Actions + rewards | Maximize reward | Game-playing AI, RLHF for chatbots |

!! Emphasize self-supervised learning. It's the secret behind LLMs: the internet doesn't come with labels, but every sentence gives you free training examples. "The cat sat on the ___" has a built-in answer.

## Why deep learning won

Older ML needed humans to engineer **features** (for example "number of exclamation marks" for spam). Deep learning learns features automatically from raw pixels, audio or text. With enough data and compute, learned features beat hand-made ones, and that's why deep learning took over around 2012.

# Part 3 - The Math Intuition (17:00 - 35:00)

> Four ideas. If you understand these four at an intuitive level, you can understand every model in this course: vectors, probability, functions with a loss, and gradient descent.

## Idea 1: Vectors - everything is a list of numbers

Computers can't read words or see images directly. Everything becomes a **vector**: an ordered list of numbers.

- An image of 28x28 pixels becomes 784 numbers (brightness of each pixel).
- A house becomes `[size_sqft, bedrooms, age] = [1500, 3, 10]`.
- A word becomes an **embedding** like `[0.21, -0.53, 0.88, ...]` with hundreds of dimensions (Session 4).

The magic: **similar things get similar vectors.** We measure similarity with the **dot product** or **cosine similarity**.

```
import numpy as np

king  = np.array([0.9, 0.8, 0.1])
queen = np.array([0.9, 0.1, 0.8])
apple = np.array([0.1, 0.5, 0.5])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

print("king-queen:", round(cosine(king, queen), 2))
print("king-apple:", round(cosine(king, apple), 2))
```

Cosine similarity ranges from -1 (opposite) to 1 (same direction). This one idea powers semantic search, recommendation systems and RAG (Sessions 13-15).

## Idea 2: Probability - models deal in likelihoods

A generative model doesn't "know" the answer; it assigns **probabilities** to possible outputs.

- A **probability distribution** lists possible outcomes and how likely each is; the probabilities add up to 1.
- **Sampling** means randomly picking an outcome according to those probabilities.
- **Softmax** turns any list of raw scores (called *logits*) into a probability distribution.

```
import numpy as np

logits = np.array([4.0, 2.0, 1.0, 0.5])       # raw scores for 4 candidate words
words  = ["Paris", "Lyon", "London", "pizza"]

def softmax(x, temperature=1.0):
    z = np.exp(x / temperature)
    return z / z.sum()

for t in [0.5, 1.0, 2.0]:
    print(t, dict(zip(words, softmax(logits, t).round(3))))
```

Notice how temperature from Session 1 is literally this division: low temperature sharpens the distribution, high temperature flattens it.

## Idea 3: Functions and loss - a model is a function with knobs

A model is a function `y = f(x; w)` where `w` are adjustable knobs called **weights** or **parameters**.

- The simplest model: `price = w * size + b` (a straight line, 2 knobs).
- GPT-style LLMs: the same idea with **billions** of knobs.

To learn, we need a way to measure how wrong the model is. That's the **loss function**.

| Task | Common loss | Intuition |
|---|---|---|
| Predict a number | Mean Squared Error (MSE) | Average of (prediction - truth) squared |
| Predict a category / next token | Cross-entropy | Penalizes low probability on the correct answer |

## Idea 4: Gradient descent - learning by walking downhill

Imagine you're blindfolded on a hilly landscape and you want to reach the lowest valley (the lowest loss). Strategy: feel the slope under your feet and take a small step downhill. Repeat.

- The **gradient** tells us the slope: which direction increases the loss.
- We move the weights in the **opposite** direction.
- The **learning rate** is the step size. Too big and you overshoot; too small and training is slow.

```
new_weight = old_weight - learning_rate * gradient
```

> That single line is how every neural network learns, from a 2-parameter line to a trillion-parameter LLM. Backpropagation, which we'll see in Session 3, is just an efficient way to compute the gradient for every weight at once.

# Part 4 - Hands-on: Gradient Descent from Scratch (35:00 - 50:00)

We'll teach a model to predict house prices from size, using only NumPy.

```
# 3_Python_Programs/session_02_ai_ml_dl_math/03_gradient_descent.py
import numpy as np
import matplotlib.pyplot as plt

# 1. Fake data: price = 3 * size + 50 + noise   (size in 100 sqft, price in $1000)
rng = np.random.default_rng(42)
size = rng.uniform(5, 30, 100)
price = 3 * size + 50 + rng.normal(0, 8, 100)

# 2. Model: price_hat = w * size + b ; start with random guesses
w, b = 0.0, 0.0
lr = 0.001
losses = []

# 3. Training loop
for step in range(5000):
    pred = w * size + b
    error = pred - price
    loss = (error ** 2).mean()          # MSE
    losses.append(loss)

    # gradients of MSE with respect to w and b
    dw = 2 * (error * size).mean()
    db = 2 * error.mean()

    # gradient descent update
    w -= lr * dw
    b -= lr * db

    if step % 1000 == 0:
        print(f"step {step:4d}  loss={loss:8.2f}  w={w:.3f}  b={b:.3f}")

print(f"\nLearned: price = {w:.2f} * size + {b:.2f}   (true: 3 * size + 50)")

# 4. Visualize
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(size, price, s=12)
xs = np.linspace(5, 30, 50)
ax[0].plot(xs, w * xs + b, color="orange")
ax[0].set_title("Data and learned line")
ax[1].plot(losses)
ax[1].set_yscale("log")
ax[1].set_title("Loss going down")
plt.show()
```

## What to show on camera

1. Run the script and watch the loss decrease every 1000 steps.
2. Change `lr` to `0.01` - the loss explodes (overshooting the valley).
3. Change `lr` to `0.00001` - learning is painfully slow.
4. Point out that `b` learns slower than `w`. Feature scaling (normalizing inputs) fixes this, a trick used in every neural network.

!! Ask viewers to pause and predict what happens to the loss curve before you change the learning rate. Prediction before observation makes the concept stick.

## The same code with scikit-learn

```
from sklearn.linear_model import LinearRegression
model = LinearRegression().fit(size.reshape(-1, 1), price)
print(model.coef_, model.intercept_)
```

Libraries hide the loop, but knowing what's inside lets you debug real models later.

# Part 5 - Use Cases & Pitfalls (50:00 - 55:00)

## Picking the right approach

| Problem | Best tool | Why |
|---|---|---|
| Tax calculation | Traditional code | Rules are known and must be exact |
| Predict customer churn from a table | Classic ML (e.g. gradient boosting) | Structured data, explainable, cheap |
| Detect defects in factory images | Deep learning (CNN) | Raw pixels, complex patterns |
| Draft replies to support tickets | Generative AI | Open-ended language output |

## Pitfalls

- **Using GenAI for everything.** An LLM is slow and expensive for problems a 5-line rule or a small classifier solves.
- **Overfitting.** A model memorizes training data and fails on new data. Always test on held-out data.
- **Garbage in, garbage out.** Biased or noisy data produces biased or noisy models.
- **Confusing correlation with causation.** Models find patterns, not reasons.

# Part 6 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- AI contains ML, which contains DL, which contains GenAI.
- ML learns rules from data; LLMs use **self-supervised** learning on raw text.
- Everything becomes **vectors**; similar meaning means similar vectors.
- Models output **probabilities**; softmax and temperature shape them.
- Learning = minimize a **loss** using **gradient descent**.

## Quiz

1. Is every ML system an AI system? Is every AI system ML?
2. Which type of learning do LLMs use during pretraining?
3. What does cosine similarity measure?
4. What happens if the learning rate is too large?
5. What does softmax do?

### Answers

1. Yes, every ML system is AI. No, some AI (rule-based systems) doesn't learn from data.
2. Self-supervised learning (predicting the next token from raw text).
3. How similar two vectors' directions are (from -1 to 1).
4. Training overshoots the minimum; the loss can oscillate or explode.
5. Converts raw scores (logits) into probabilities that sum to 1.

## Homework

1. Run `03_gradient_descent.py` and experiment with three learning rates. Screenshot the loss curves.
2. Add a second feature (e.g. number of bedrooms) and extend the gradient code.
3. Write three examples from your own life for each type of learning.

## Next session

> Next time we build a real neural network from scratch: neurons, layers, activation functions and backpropagation, the engine behind every model in this course. See you in Session 3 on MVC!
