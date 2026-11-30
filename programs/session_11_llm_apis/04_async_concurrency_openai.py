"""
Session 11 - Part 6 - Many requests at once with async + a semaphore (OpenAI).
The semaphore limits requests in flight so you respect rate limits.

Run: python 04_async_concurrency_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import asyncio, time
from common.config import async_openai_client, OPENAI_MODEL

client = async_openai_client()
sem = asyncio.Semaphore(5)          # at most 5 requests at the same time


async def classify(text):
    async with sem:
        r = await client.responses.create(model=OPENAI_MODEL, max_output_tokens=16,
                                          input=f"Sentiment (positive/negative/neutral), one word only:\n{text}")
        return r.output_text.strip()


async def main():
    reviews = ["Loved it!", "Terrible service", "It was okay", "Best purchase ever", "Broke in a week",
               "Delivery was fast", "Not worth the price", "Average quality"]
    t0 = time.time()
    results = await asyncio.gather(*(classify(t) for t in reviews))
    for t, s in zip(reviews, results):
        print(f"{s:10} | {t}")
    print(f"{len(reviews)} requests in {time.time() - t0:.1f}s (concurrently)")

asyncio.run(main())
