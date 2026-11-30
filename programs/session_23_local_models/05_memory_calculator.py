"""
Session 23 - Part 3 - Will this model fit on my machine?  memory ~= params x bytes/param x 1.2
Run: python 05_memory_calculator.py
"""
BYTES = {"FP16": 2.0, "Q8": 1.0, "Q5_K_M": 0.69, "Q4_K_M": 0.6}
for params in (3, 8, 14, 32, 70):
    row = "  ".join(f"{k}:{params * v * 1.2:6.1f}GB" for k, v in BYTES.items())
    print(f"{params:>3}B  {row}")
