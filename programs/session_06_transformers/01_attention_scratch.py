"""
Session 6 - Part 5, Demo 1 - Scaled dot-product attention from scratch.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
Query = what I'm looking for, Key = what I offer, Value = what I pass on.

Run: python 01_attention_scratch.py        (needs torch)
Expected: a 4x4 weight matrix; each row sums to 1; zeros above the diagonal (causal mask).
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, d = 4, 8                                      # 4 tokens, 8-dimensional embeddings
x = torch.randn(T, d)                            # pretend these are token embeddings

# STEP 1: three learned projections (random here) give queries, keys and values
Wq, Wk, Wv = (torch.randn(d, d) for _ in range(3))
Q, K, V = x @ Wq, x @ Wk, x @ Wv

# STEP 2: score every query against every key, then scale
scores = Q @ K.T / d ** 0.5                      # shape (T, T)

# STEP 3: causal mask - a token may not look at FUTURE tokens
mask = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(mask == 0, float("-inf"))

# STEP 4: softmax each row into weights, then mix the values
weights = F.softmax(scores, dim=-1)
out = weights @ V

print("Attention weights (rows sum to 1):\n", weights.round(decimals=2))
print("Output shape:", tuple(out.shape))
