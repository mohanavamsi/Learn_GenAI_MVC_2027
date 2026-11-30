"""
Session 6 - Part 5, Demo 2 - A mini GPT (decoder-only Transformer) trained on characters.

Components (exactly the diagram from the session):
  token embedding + position embedding
  N x [ LayerNorm -> causal multi-head self-attention -> residual
        LayerNorm -> feed-forward (Linear-GELU-Linear) -> residual ]
  final LayerNorm -> Linear to vocabulary logits

Run: python 02_mini_gpt.py      (needs torch; CPU ok, a few minutes)
Uses the text in ../session_05_sequence_models/data/input.txt - compare with the LSTM!
"""
import pathlib
import torch
import torch.nn as nn

torch.manual_seed(0)
BLOCK, BATCH, STEPS = 64, 32, 1500

# STEP 1: load the text and turn every character into a number (a tiny character-level tokenizer)
text = (pathlib.Path(__file__).resolve().parents[1] / "session_05_sequence_models" / "data" / "input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}          # char -> id
itos = {i: c for c, i in stoi.items()}              # id -> char
data = torch.tensor([stoi[c] for c in text])
VOCAB = len(chars)


# STEP 2: the model - attention lets every token look back at the earlier tokens


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_len=BLOCK):
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)          # Q, K, V in one matrix multiply
        self.proj = nn.Linear(d_model, d_model)
        self.register_buffer("mask", torch.tril(torch.ones(max_len, max_len)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # split channels into heads: (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / (k.size(-1) ** 0.5)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)   # re-join the heads
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))     # tokens COMMUNICATE (pre-norm + residual)
        x = x + self.ffn(self.ln2(x))      # each token COMPUTES
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab, d_model=128, n_layers=4, n_heads=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(BLOCK, d_model)
        self.blocks = nn.Sequential(*[Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        return self.head(self.ln(self.blocks(x)))              # next-token logits at EVERY position

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8):
        for _ in range(n):
            logits = self(idx[:, -BLOCK:])[:, -1] / temperature
            nxt = torch.multinomial(logits.softmax(-1), 1)
            idx = torch.cat([idx, nxt], dim=1)                 # append and repeat (autoregressive)
        return idx


model = MiniGPT(VOCAB)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
START = stoi[text[0]]                                # generation starts from the first character of the text

# STEP 3: training loop - predict the next character at every position
for step in range(STEPS):
    ix = torch.randint(len(data) - BLOCK - 1, (BATCH,))
    x = torch.stack([data[i:i + BLOCK] for i in ix])           # inputs
    y = torch.stack([data[i + 1:i + BLOCK + 1] for i in ix])   # targets = inputs shifted by one
    loss = nn.functional.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == STEPS - 1:
        model.eval()
        sample = model.generate(torch.tensor([[START]]), 200)[0].tolist()
        model.train()
        print(f"\n=== step {step}  loss {loss.item():.3f} ===\n" + "".join(itos[i] for i in sample))
