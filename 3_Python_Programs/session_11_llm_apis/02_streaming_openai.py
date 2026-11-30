"""
Session 11 - Part 4 - Streaming tokens as they are generated (OpenAI).
Users see text immediately instead of waiting for the full answer.

Run: python 02_streaming_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import time
from common.config import openai_client, OPENAI_MODEL

t0, first = time.time(), None
with openai_client().responses.stream(model=OPENAI_MODEL, input="Explain recursion with a short story.",
                                      max_output_tokens=600) as stream:
    for event in stream:                                   # many small events arrive
        if event.type == "response.output_text.delta":
            first = first or time.time()
            print(event.delta, end="", flush=True)
    final = stream.get_final_response()
print(f"\n\ntime to first token: {first - t0:.2f}s, total: {time.time() - t0:.2f}s, usage: {final.usage.output_tokens} out")
