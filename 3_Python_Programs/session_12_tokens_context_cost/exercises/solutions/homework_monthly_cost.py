"""Session 12 homework - solution: monthly cost with and without caching (example prices)."""
SYSTEM_TOKENS, CONTEXT_TOKENS, OUTPUT_TOKENS, N = 2000, 500, 300, 50_000
PRICE_IN, PRICE_OUT = 0.40, 1.60          # example USD per 1M tokens - replace with current prices
for cached_fraction in (0.0, 0.8):
    inp = (SYSTEM_TOKENS + CONTEXT_TOKENS) * N
    effective_in = inp * (1 - cached_fraction) + inp * cached_fraction * 0.25   # cached tokens ~75% cheaper
    cost = effective_in * PRICE_IN / 1e6 + OUTPUT_TOKENS * N * PRICE_OUT / 1e6
    print(f"cached {cached_fraction:.0%}: ${cost:,.2f} / month")
