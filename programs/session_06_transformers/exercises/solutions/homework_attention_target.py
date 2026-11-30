"""Session 6 homework - solution: hand-designed queries and keys."""
import torch

K = torch.tensor([[0.0, 1.0], [5.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])   # key of token 1 points along x
Q = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])    # query of token 3 points along x
scores = (Q @ K.T) / 2 ** 0.5
scores = scores.masked_fill(torch.tril(torch.ones(4, 4)) == 0, float("-inf"))
w = scores.softmax(-1)
print(w.round(decimals=2))
print("Token 3 attends most to token", int(w[3].argmax()))
