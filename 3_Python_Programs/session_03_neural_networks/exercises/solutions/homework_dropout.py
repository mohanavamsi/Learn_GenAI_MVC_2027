"""Session 3 homework - solution: dropout vs no dropout on a harder moons dataset."""
import torch, torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split


def run(dropout):
    torch.manual_seed(0)
    X, y = make_moons(n_samples=600, noise=0.35, random_state=1)
    Xtr, Xte, ytr, yte = [torch.tensor(a, dtype=torch.float32) for a in train_test_split(X, y, test_size=0.3, random_state=0)]
    layers = [nn.Linear(2, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1)]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(1000):
        opt.zero_grad(); loss = nn.functional.binary_cross_entropy_with_logits(model(Xtr).squeeze(), ytr); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return ((model(Xte).squeeze() > 0).float() == yte).float().mean().item()


print(f"no dropout : {run(0.0):.2%}")
print(f"dropout 0.2: {run(0.2):.2%}")
# Parameter count by hand: (2*32+32) + (32*32+32) + (32*1+1) = 96 + 1056 + 33 = 1185
