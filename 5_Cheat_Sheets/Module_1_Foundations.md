# Module 1 Cheat Sheet: Foundations (Sessions 1-6)

## The big picture

| Term | In one line |
|---|---|
| AI > ML > Deep Learning > GenAI | Each is a subset of the one before; GenAI **creates** new content |
| Model | A function with millions or billions of learned numbers (**parameters**) |
| Training | Show examples, measure the error (**loss**), nudge the parameters, repeat |
| Inference | Using the trained model to answer |
| LLM | A huge Transformer trained to predict the **next token** |

## Core maths in one table

| Idea | Formula / rule | Session |
|---|---|---|
| Cosine similarity | `a·b / (‖a‖ ‖b‖)`: 1 = same direction, 0 = unrelated | 2 |
| Softmax | `exp(z_i) / sum(exp(z))`: scores to probabilities that add up to 1 | 2 |
| Temperature | divide the scores by T before softmax: low T = focused, high T = creative | 1, 2 |
| Gradient descent | `w = w - learning_rate * gradient` | 2 |
| Neuron | `activation(w·x + b)` | 3 |
| Attention | `softmax(Q Kᵀ / √d) V` | 6 |

## The training loop (PyTorch)

```
for epoch in range(epochs):
    opt.zero_grad()                        # 1. clear old gradients
    loss = loss_fn(model(x), y)            # 2. forward pass + loss
    loss.backward()                        # 3. backpropagation
    opt.step()                             # 4. update the weights
```

## Learning rate: what you see

| Learning rate | Loss curve |
|---|---|
| Too high | jumps around or explodes |
| Too low | falls painfully slowly |
| Good | falls fast, then levels off |

## Tokens and embeddings (Session 4)

- 1 English token is about 4 characters, or 0.75 words. Telugu and Hindi use more tokens for the same meaning.
- **BPE** builds a vocabulary by merging the most frequent pairs of symbols.
- An **embedding** is a vector of meaning: "I forgot my login" lands close to "reset my password".

## From RNNs to Transformers (Sessions 5-6)

| Model | Reads text | Weakness |
|---|---|---|
| RNN | one word at a time, with a hidden state | forgets long contexts; slow (sequential) |
| LSTM | the same, plus gates that choose what to keep | still sequential |
| Transformer | all tokens at once with self-attention | cost grows with length squared (fixed with tricks) |

**A Transformer block:** LayerNorm, then multi-head self-attention (tokens *communicate*), then a residual add;
LayerNorm, then a feed-forward network (each token *computes*), then a residual add. A causal mask stops tokens
from seeing the future.

**The bridge to LLMs (Session 5):** your LSTM predicts the next character; GPT-2 predicts the next token from
50,257 options. `03_next_token_llm.py` shows those probabilities: generation = predict, sample, append, repeat.

## Programs to remember
`02_softmax_temperature.py` · `03_gradient_descent.py` · `02_xor_numpy.py` · `02_tokenizers_tiktoken.py` ·
`04_semantic_similarity.py` · `02_mini_gpt.py` (a full GPT in about 90 lines)
