title: Attention & the Transformer Architecture
module: Module 1 - Foundations

# Session Overview

This is the most important architecture session in the course. In 2017 the paper **"Attention Is All You Need"** threw away recurrence and built a model purely from attention. That model, the **Transformer**, is the foundation of GPT, Claude, Gemini, Llama, BERT, Stable Diffusion's text encoder, Whisper and more. Today we take it apart piece by piece and code self-attention from scratch.

## Learning Objectives

- Explain self-attention using queries, keys and values
- Compute scaled dot-product attention by hand and in code
- Understand multi-head attention and why it helps
- Understand positional encoding, feed-forward layers, residuals and layer norm
- Distinguish encoder-only, decoder-only and encoder-decoder Transformers
- Understand causal masking and how GPT-style models generate text

## Prerequisites

- Sessions 3-5
- `pip install torch numpy`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | "The animal didn't cross the street because it was tired" |
| 05:00 - 20:00 | Self-attention | Q, K, V; scaled dot-product; worked example |
| 20:00 - 30:00 | The full block | Multi-head, positional encoding, FFN, residual, layer norm |
| 30:00 - 37:00 | Transformer families | Encoder, decoder, encoder-decoder; causal mask |
| 37:00 - 50:00 | Hands-on | Self-attention and a mini GPT block in PyTorch |
| 50:00 - 55:00 | Limitations | Quadratic cost, context length, modern fixes |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Module 2 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome to Session 6 of MVC's GenAI series. Read this sentence: "The animal didn't cross the street because IT was too tired." What does "it" refer to? The animal. Now change one word: "...because IT was too wide." Now "it" is the street! You resolved that instantly by relating "it" to every other word. That's exactly what self-attention does, for every word, in parallel. Let's see how.

# Part 2 - Self-Attention (05:00 - 20:00)

## The core idea

For every token, self-attention asks: **which other tokens in this sequence are relevant to me, and how much?** It then builds a new representation of the token as a weighted mix of the relevant tokens' information.

## Queries, Keys and Values

Each token's embedding `x` is multiplied by three learned matrices to produce three vectors:

| Vector | Role | Library analogy |
|---|---|---|
| Query (Q = x Wq) | What am I looking for? | Your search request |
| Key (K = x Wk) | What do I contain / offer? | The label on each book's spine |
| Value (V = x Wv) | The information I'll pass along | The book's actual content |

> Think of a YouTube search. Your query is what you type. Each video has keys: title, tags. YouTube matches query to keys and ranks results, and then you watch a weighted mix of the values, the content. Attention does this softly: instead of picking one video, it blends all of them by relevance.

## Scaled dot-product attention

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
```

Step by step:

1. **Scores:** dot product of each query with every key (`Q K^T`). High score = relevant.
2. **Scale:** divide by `sqrt(d_k)` so large dimensions don't push softmax into extreme values.
3. **Softmax:** turn each row of scores into weights summing to 1.
4. **Weighted sum:** multiply weights by V to get the output for each token.

## A worked mini example

Three tokens: "it", "animal", "street". Suppose the query for "it" scores against the keys:

| Key token | Raw score | After softmax |
|---|---|---|
| it | 1.0 | 0.12 |
| animal | 3.0 | 0.82 |
| street | 0.2 | 0.06 |

The new vector for "it" is `0.12*V_it + 0.82*V_animal + 0.06*V_street`: it now carries the meaning "the animal". Every token does this simultaneously, which is why Transformers parallelize so well on GPUs.

# Part 3 - The Full Transformer Block (20:00 - 30:00)

## Multi-head attention

One attention head learns one kind of relationship. **Multi-head attention** runs several heads in parallel, each with its own Wq, Wk, Wv, then concatenates the results. Different heads learn different patterns: syntax (subject-verb), coreference ("it" -> "animal"), nearby words, and so on. GPT-3 has 96 heads per layer.

## Positional encoding

Attention by itself has **no notion of order**: "dog bites man" and "man bites dog" would look the same. We add position information to each embedding:

- **Sinusoidal encodings** (original paper): fixed sine/cosine waves of different frequencies.
- **Learned positional embeddings** (GPT-2, BERT).
- **RoPE - Rotary Position Embeddings** (Llama, most modern LLMs): rotate Q and K by an angle depending on position, which encodes relative distance.

## The rest of the block

```
           input embeddings + positions
                     |
        +------------+-------------+
        |                          |
   [Multi-Head Self-Attention]     |   (residual connection)
        |                          |
        +-----------(+)------------+
                     |
                [LayerNorm]
                     |
        +------------+-------------+
        |                          |
   [Feed-Forward Network]          |   (residual connection)
   (Linear -> GELU -> Linear)      |
        |                          |
        +-----------(+)------------+
                     |
                [LayerNorm]
                     |
               to next block (x N layers)
```

| Component | Purpose |
|---|---|
| Multi-head attention | Tokens exchange information ("communication") |
| Feed-forward network | Each token processes its information independently ("computation"); stores much of the model's knowledge |
| Residual connections | Add the input back to the output, so gradients flow through deep stacks (recall vanishing gradients) |
| Layer normalization | Keeps activations at a stable scale; modern LLMs put it before each sub-layer (pre-norm) |

Stack this block N times (12 in GPT-2 small, ~100+ in frontier models). On top sits a final linear layer projecting to vocabulary size, then softmax gives next-token probabilities.

# Part 4 - Transformer Families (30:00 - 37:00)

| Family | Attention | Trained to | Best for | Examples |
|---|---|---|---|---|
| Encoder-only | Bidirectional (sees all tokens) | Fill in masked words | Understanding: classification, embeddings, search | BERT, RoBERTa |
| Decoder-only | Causal (sees only previous tokens) | Predict the next token | Generation: chat, code, reasoning | GPT, Claude, Llama, Gemini |
| Encoder-decoder | Encoder bidirectional + decoder causal with cross-attention | Map input sequence to output sequence | Translation, summarization | Original Transformer, T5, Whisper |

## The causal mask

In a decoder, when predicting token 5, the model must not peek at tokens 6, 7, ... We set those attention scores to negative infinity before softmax, so their weights become 0.

```
           The   cat   sat   on
The      [  ok    -     -     -  ]
cat      [  ok    ok    -     -  ]
sat      [  ok    ok    ok    -  ]
on       [  ok    ok    ok    ok ]
```

With the mask, one forward pass over a training sentence gives a next-token prediction at **every position at once**, a massive training speed-up compared with RNNs.

## How generation works (inference)

1. Feed the prompt tokens through the model.
2. Take the probabilities for the next token at the last position; sample one (temperature, top-p).
3. Append it to the sequence and repeat until an end token or the max length.
4. A **KV cache** stores keys and values from previous tokens so each new step only computes the newest token.

# Part 5 - Hands-on (37:00 - 50:00)

## Demo 1: Scaled dot-product attention from scratch

```
# 3_Python_Programs/session_06_transformers/01_attention_scratch.py
import torch, torch.nn.functional as F
torch.manual_seed(0)

T, d = 4, 8                      # 4 tokens, 8-dim embeddings
x = torch.randn(T, d)
Wq, Wk, Wv = (torch.randn(d, d) for _ in range(3))
Q, K, V = x @ Wq, x @ Wk, x @ Wv

scores = Q @ K.T / d ** 0.5                       # (T, T)
mask = torch.tril(torch.ones(T, T))               # causal mask
scores = scores.masked_fill(mask == 0, float("-inf"))
weights = F.softmax(scores, dim=-1)
out = weights @ V

print("Attention weights (rows sum to 1):\n", weights.round(decimals=2))
print("Output shape:", out.shape)
```

## Demo 2: A mini GPT block

```
# Simplified from 3_Python_Programs/session_06_transformers/02_mini_gpt.py
import torch, torch.nn as nn

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_len=256):
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.register_buffer("mask", torch.tril(torch.ones(max_len, max_len)))
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # split into heads: (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / (k.size(-1) ** 0.5)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self, d_model=128, n_heads=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # communicate (pre-norm + residual)
        x = x + self.ffn(self.ln2(x))    # compute
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab, d_model=128, n_layers=4, n_heads=4, max_len=256):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.Sequential(*[Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)
    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        return self.head(self.ln(self.blocks(x)))   # logits for next token

model = MiniGPT(vocab=65)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")
print(model(torch.randint(0, 65, (2, 32))).shape)   # (batch, time, vocab)
```

**Challenge for viewers:** replace the `CharLSTM` in Session 5's training script with `MiniGPT`. Same data, same loop, and you'll get a Transformer that writes text. Compare its quality and speed with the LSTM.

!! Recommend Andrej Karpathy's free "Let's build GPT from scratch" video and the "nanoGPT" repo as companion material for motivated viewers.

# Part 6 - Limitations & Modern Improvements (50:00 - 55:00)

| Limitation | Modern fix |
|---|---|
| Attention cost grows with the square of sequence length | FlashAttention (memory-efficient exact attention), sliding-window and sparse attention |
| KV cache memory at long context | Grouped-query attention (GQA), multi-query attention, KV cache compression |
| Compute cost of huge dense models | Mixture-of-Experts (MoE): only some feed-forward "experts" activate per token |
| Position generalization | RoPE with scaling methods to extend context windows |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Self-attention: every token looks at every other token and mixes their information by relevance.
- Q, K, V: query = what I need, key = what I offer, value = what I pass on.
- Transformer block = multi-head attention + feed-forward, each wrapped in residual + layer norm.
- Decoder-only with causal mask = GPT-style LLMs.
- Transformers parallelize across the sequence, which is why they scale.

## Quiz

1. What do Q, K and V stand for and what does each do?
2. Why divide by the square root of d_k?
3. Why do Transformers need positional encoding?
4. What does the causal mask prevent?
5. Which family is BERT and which family is Claude?

### Answers

1. Query (what a token looks for), Key (what each token offers for matching), Value (information that gets mixed into the output).
2. To keep dot products from growing too large, which would make softmax extremely peaked and gradients tiny.
3. Attention itself is order-agnostic; positions tell the model word order.
4. Tokens attending to future tokens during training and generation.
5. BERT is encoder-only; Claude is a decoder-only style generative model.

## Homework

1. Run `01_attention_scratch.py` and change the inputs so token 3 attends mostly to token 1.
2. Train `MiniGPT` on the Session 5 dataset and compare with the LSTM.
3. Read the "Attention Is All You Need" abstract and Figure 1; label every component we discussed.

## Next session

> Module 1 complete! You now understand the building blocks. In Module 2 we zoom out to real LLMs. Session 7: how LLMs are trained, pretraining data, scaling laws, compute, and how a base model becomes an assistant. See you on MVC!
