"""
Session 11 - Part 6 - A production-style LLM client (Gemini).

Features: retries with exponential backoff, logging of latency/tokens, running token totals,
and a warning when the answer was cut off (finish reason MAX_TOKENS).

We write the retry loop ourselves to SHOW exponential backoff with jitter:
wait 1s, 2s, 4s, 8s (+ random) between retries of 429 / 5xx errors. Never retry 400/401/403 -
those are mistakes in the request or the key, and retrying won't fix them.
(The OpenAI version uses the retries built into its SDK instead.)

Run:      python 01_robust_client_gemini.py
Expected: log lines with latency and tokens, 3 tips, then a "truncated" warning for the 2nd call.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import logging, random, time
from google.genai import errors
from common.config import gemini_client, gemini_config, GEMINI_MODEL

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("llm")
RETRYABLE = {429, 500, 502, 503, 504}          # rate limit + server errors: worth trying again


class LLMClient:
    def __init__(self, model=GEMINI_MODEL, max_retries=4):
        # retries=False: switch off the SDK's automatic retries so OUR loop below does the retrying
        self.client = gemini_client(retries=False)
        self.model, self.max_retries = model, max_retries
        self.total_in = self.total_out = 0

    def chat(self, prompt, system=None, max_tokens=1024):
        # STEP 1: call the model, retrying only the errors that can succeed later
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=gemini_config(system_instruction=system, max_output_tokens=max_tokens))
                break
            except errors.APIError as e:
                if e.code not in RETRYABLE or attempt == self.max_retries:
                    log.error("API error %s: %s", e.code, e.message); raise
                wait = 2 ** attempt + random.random()            # exponential backoff + jitter
                log.warning("Error %s - retrying in %.1fs", e.code, wait)
                time.sleep(wait)

        # STEP 2: log what happened and keep running totals (this is how you track cost)
        u = r.usage_metadata
        self.total_in += u.prompt_token_count
        self.total_out += u.candidates_token_count or 0
        reason = r.candidates[0].finish_reason.name
        log.info("model=%s latency=%.2fs in=%d out=%s finish=%s", self.model, time.time() - t0,
                 u.prompt_token_count, u.candidates_token_count, reason)

        # STEP 3: warn when the answer was cut off by max_tokens
        if reason == "MAX_TOKENS":
            log.warning("Response truncated - raise max_tokens")
        return r.text or ""


if __name__ == "__main__":
    llm = LLMClient()
    print(llm.chat("Give me 3 tips for learning GenAI.", max_tokens=300))
    print(llm.chat("Write a 500-word essay on GPUs.", max_tokens=50))   # forces a truncation warning
    print("Totals:", llm.total_in, "in /", llm.total_out, "out")
