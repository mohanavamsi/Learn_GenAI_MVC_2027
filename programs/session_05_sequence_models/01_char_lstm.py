"""
Session 5 - Part 5 (37:00-50:00) - A character-level LSTM that writes text.

This is a real (tiny) generative language model:
  input: 100 characters  ->  target: the same 100 characters shifted by one
  i.e. at every position, predict the NEXT character.

Run: python 01_char_lstm.py              (needs torch; CPU works, ~3-5 min)
Data: data/input.txt (replace it with any text: a book, song lyrics, your video transcripts)
Watch: step 0 = random characters, step 500 = words appear, step 2000 = style emerges.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import torch
import torch.nn as nn
from common.config import data_path

torch.manual_seed(0)
STEPS, SEQ_LEN, BATCH = 2001, 100, 64

# STEP 1: load text and build a character vocabulary
text = data_path(__file__, "input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}          # char -> id
itos = {i: c for c, i in stoi.items()}              # id -> char
data = torch.tensor([stoi[c] for c in text])
vocab = len(chars)
print(f"{len(text)} characters, vocab size {vocab}")


# STEP 2: the model = embedding -> 2-layer LSTM -> linear layer to vocab logits
class CharLSTM(nn.Module):
    def __init__(self, vocab, emb=64, hidden=256, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, x, state=None):
        out, state = self.lstm(self.embed(x), state)
        return self.head(out), state


model = CharLSTM(vocab)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = nn.CrossEntropyLoss()


def get_batch():
    """Random chunks of text; targets are shifted one character to the right."""
    ix = torch.randint(len(data) - SEQ_LEN - 1, (BATCH,))
    x = torch.stack([data[i:i + SEQ_LEN] for i in ix])
    y = torch.stack([data[i + 1:i + SEQ_LEN + 1] for i in ix])
    return x, y


@torch.no_grad()
def generate(start="The ", n=300, temperature=0.8):
    """Sample one character at a time, feeding each prediction back in."""
    model.eval()
    out, state = start, None
    logits, state = model(torch.tensor([[stoi.get(c, 0) for c in start]]), state)
    for _ in range(n):
        probs = torch.softmax(logits[0, -1] / temperature, dim=-1)   # temperature again!
        nxt = torch.multinomial(probs, 1).item()
        out += itos[nxt]
        logits, state = model(torch.tensor([[nxt]]), state)
    model.train()
    return out


# STEP 3: training loop
for step in range(STEPS):
    x, y = get_batch()
    logits, _ = model(x)
    loss = loss_fn(logits.reshape(-1, vocab), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # tame exploding gradients
    opt.step()
    if step % 500 == 0:
        print(f"\n=== step {step}  loss {loss.item():.3f} ===")
        print(generate())
