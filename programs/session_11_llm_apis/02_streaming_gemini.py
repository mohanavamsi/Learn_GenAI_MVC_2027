"""
Session 11 - Part 4 - Streaming tokens as they are generated (Gemini).

Without streaming, the user stares at a blank screen until the WHOLE answer is ready.
With streaming, text appears as it is generated - the total time is the same, but it feels fast.
We measure "time to first token" (what users feel) vs total time.

Run:      python 02_streaming_gemini.py      (1 request)
Expected: the story appears piece by piece, then the two timings.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import time
from common.config import gemini_client, gemini_config, GEMINI_MODEL

t0, first = time.time(), None
# STEP 1: generate_content_stream returns chunks as soon as they are ready
for chunk in gemini_client().models.generate_content_stream(
        model=GEMINI_MODEL, contents="Explain recursion with a short story.",
        config=gemini_config(max_output_tokens=600)):
    first = first or time.time()                     # remember when the FIRST chunk arrived
    print(chunk.text or "", end="", flush=True)      # STEP 2: print each piece immediately (flush!)
print(f"\n\ntime to first token: {first - t0:.2f}s, total: {time.time() - t0:.2f}s")
