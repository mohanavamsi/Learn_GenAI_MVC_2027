"""
Session 11 - Part 6 - Many requests at once with async + a semaphore (Gemini).

Calling the API one request after another wastes time waiting. With asyncio we start many
requests together; a semaphore caps how many run at the same moment, so you respect rate limits.
client.aio gives async versions of every method.

Run:      python 04_async_concurrency_gemini.py      (8 requests)
Expected: a sentiment label for each review, finished in about the time of 1-2 requests.
Note:     on the free tier, lower the semaphore (e.g. 2) if you see 429 errors.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import asyncio, time
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()
sem = asyncio.Semaphore(5)          # at most 5 requests at the same time


async def classify(text):
    async with sem:                                      # wait here if 5 requests are already running
        r = await client.aio.models.generate_content(
            model=GEMINI_MODEL, config=gemini_config(max_output_tokens=10),
            contents=f"Sentiment (positive/negative/neutral), one word only:\n{text}")
        return (r.text or "").strip()


async def main():
    reviews = ["Loved it!", "Terrible service", "It was okay", "Best purchase ever", "Broke in a week",
               "Delivery was fast", "Not worth the price", "Average quality"]
    t0 = time.time()
    results = await asyncio.gather(*(classify(t) for t in reviews))   # start ALL requests, wait for all to finish
    for t, s in zip(reviews, results):
        print(f"{s:10} | {t}")
    print(f"{len(reviews)} requests in {time.time() - t0:.1f}s (concurrently)")

asyncio.run(main())
