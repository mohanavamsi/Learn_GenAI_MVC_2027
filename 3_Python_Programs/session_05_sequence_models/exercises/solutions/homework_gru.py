"""Session 5 homework - solution: LSTM vs GRU final loss (short run for speed)."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import torch, torch.nn as nn
from common.config import data_path

text = data_path(__file__, "input.txt").read_text(encoding="utf-8")
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text]); V = len(chars)


def train(rnn_cls, steps=600):
    torch.manual_seed(0)
    emb, rnn, head = nn.Embedding(V, 64), rnn_cls(64, 256, 2, batch_first=True), nn.Linear(256, V)
    params = list(emb.parameters()) + list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    for _ in range(steps):
        ix = torch.randint(len(data) - 101, (32,))
        x = torch.stack([data[i:i + 100] for i in ix]); y = torch.stack([data[i + 1:i + 101] for i in ix])
        out, _ = rnn(emb(x))
        loss = nn.functional.cross_entropy(head(out).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


print("LSTM final loss:", round(train(nn.LSTM), 3))
print("GRU  final loss:", round(train(nn.GRU), 3))
