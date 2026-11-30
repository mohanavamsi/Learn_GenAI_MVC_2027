"""
Session 21 - Part 2/3 - GPU memory math and LoRA parameter counts (no GPU needed).

Full fine-tuning ~16 bytes/parameter (weights + gradients + Adam states + master weights).
LoRA trains only B (d x r) and A (r x d) per adapted matrix.

Run: python 01_memory_math.py
"""
for name, params_b in [("1B", 1), ("8B", 8), ("70B", 70)]:
    print(f"{name:>4}: full FT ~{params_b * 16:5.0f} GB | inference BF16 ~{params_b * 2:4.0f} GB | 4-bit ~{params_b * 0.55:5.1f} GB")

d = 4096
for r in (8, 16, 64):
    lora = d * r + r * d
    print(f"rank {r:2}: {lora:,} trainable vs {d * d:,} full  ({lora / (d * d):.2%})")
