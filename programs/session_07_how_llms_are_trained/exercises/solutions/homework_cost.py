"""Session 7 homework - solution."""
for gpu_flops in (4e14, 1e14):
    flops = 6 * 1e9 * 100e9
    hours = flops / gpu_flops / 3600
    print(f"GPU {gpu_flops:.0e} FLOP/s -> {hours:,.0f} GPU-hours  ~${hours * 2:,.0f}")
# Example ratio: an 8B model trained on 15T tokens -> 15e12 / 8e9 = 1875 tokens per parameter.
