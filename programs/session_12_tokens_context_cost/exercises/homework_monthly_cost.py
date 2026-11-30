"""
Session 12 homework: estimate the monthly cost of YOUR chatbot idea.
TODO: fill the numbers (current prices from the provider pricing page) and run.
"""
SYSTEM_TOKENS = 2000
CONTEXT_TOKENS = 500
OUTPUT_TOKENS = 300
CONVERSATIONS_PER_MONTH = 50_000
PRICE_IN, PRICE_OUT = 0.0, 0.0        # TODO: USD per 1M tokens
CACHED_FRACTION, CACHE_DISCOUNT = 0.0, 0.75   # TODO: share of input that is cached, discount on cached tokens
