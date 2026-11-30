"""
Session 3 - Part 5, Demo 2 - The same idea in PyTorch (needs: pip install torch).

PyTorch computes gradients automatically (autograd), so we only write the forward pass.
The 4-line heartbeat of training - zero_grad, forward/loss, backward, step - is the
SAME loop used to train LLMs, just with more data and GPUs.

Run: python 03_moons_pytorch.py
Expected: test accuracy around 95%+
"""
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

torch.manual_seed(0)

# STEP 1: data - two interleaving half-moons (not separable by a line)
X, y = make_moons(n_samples=1000, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
ytr, yte = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yte, dtype=torch.float32)

# STEP 2: model - 2 hidden layers with ReLU activations
model = nn.Sequential(
    nn.Linear(2, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),                 # one output logit
)
loss_fn = nn.BCEWithLogitsLoss()      # binary cross-entropy (works on raw logits)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

# STEP 3: training loop
for epoch in range(300):
    opt.zero_grad()                           # 1. clear old gradients
    loss = loss_fn(model(Xtr).squeeze(), ytr) # 2. forward pass + loss
    loss.backward()                           # 3. backpropagation
    opt.step()                                # 4. gradient descent update
    if epoch % 50 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

# STEP 4: evaluate on data the model never saw
with torch.no_grad():
    acc = ((model(Xte).squeeze() > 0).float() == yte).float().mean()
print(f"Test accuracy: {acc:.2%}")
print("Parameters:", sum(p.numel() for p in model.parameters()))
