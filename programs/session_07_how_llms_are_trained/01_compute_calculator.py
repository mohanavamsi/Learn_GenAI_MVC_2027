"""
Session 7 - Part 6, Demo 2 - Training compute calculator.

Rule of thumb: training FLOPs  C = 6 * N * D
   N = parameters, D = training tokens
We convert FLOPs to GPU-hours and dollars.

Run: python 01_compute_calculator.py     (no API key needed)
"""
GPU_FLOPS = 4e14        # useful FLOP/s of one modern GPU at ~40% utilisation (BF16)
PRICE_PER_HOUR = 2.0    # USD per GPU-hour (cloud rental, rough)


def training_cost(params_billion, tokens_trillion):
    flops = 6 * params_billion * 1e9 * tokens_trillion * 1e12     # C = 6 N D
    gpu_hours = flops / GPU_FLOPS / 3600
    return flops, gpu_hours, gpu_hours * PRICE_PER_HOUR


print(f"{'model':<14}{'FLOPs':>10}{'GPU-hours':>14}{'cost':>12}")
for name, n, d in [("1B / 0.1T", 1, 0.1), ("7B / 2T", 7, 2), ("70B / 15T", 70, 15), ("400B / 15T", 400, 15)]:
    f, h, cost = training_cost(n, d)
    print(f"{name:<14}{f:>10.1e}{h:>14,.0f}{'$' + format(cost / 1e6, ',.1f') + 'M':>12}")

# Chinchilla rule: compute-optimal training uses ~20 tokens per parameter.
for n in [1, 7, 70]:
    print(f"Chinchilla-optimal tokens for a {n}B model: ~{20 * n}B tokens")
