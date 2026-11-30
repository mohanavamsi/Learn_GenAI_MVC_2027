"""
Session 3 homework: add dropout to the moons network and compare test accuracy.

TODO:
  1. Copy 03_moons_pytorch.py here.
  2. Add nn.Dropout(0.2) after each ReLU.
  3. Call model.train() before training and model.eval() before testing.
  4. Compare test accuracy with and without dropout (use noise=0.35 to make it harder).
  5. Count the parameters by hand: Linear(2,32) -> Linear(32,32) -> Linear(32,1). Check with code.
"""
