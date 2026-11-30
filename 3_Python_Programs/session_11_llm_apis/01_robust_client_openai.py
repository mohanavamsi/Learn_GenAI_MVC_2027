"""
Session 11 - Part 6 - A production-style LLM client (OpenAI).

Features: retries with backoff (built into the SDK), timeout, logging of latency/tokens,
running token totals, and a warning when the answer was cut off (status "incomplete").

Run: python 01_robust_client_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import logging, time
import openai
from common.config import openai_client, OPENAI_MODEL

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("llm")


class LLMClient:
    def __init__(self, model=OPENAI_MODEL):
        # SDK retries 429/5xx/connection errors with exponential backoff
        self.client = openai_client().with_options(max_retries=4, timeout=60)
        self.model = model
        self.total_in = self.total_out = 0

    def chat(self, prompt, system=None, max_tokens=1024, history=None):
        messages = (history or []) + [{"role": "user", "content": prompt}]
        t0 = time.time()
        try:
            r = self.client.responses.create(model=self.model, instructions=system,
                                             input=messages, max_output_tokens=max_tokens)
        except openai.RateLimitError:
            log.warning("Rate limited even after retries"); raise
        except openai.APIStatusError as e:                 # 400/401/403 etc. - do NOT retry these
            log.error("API error %s: %s", e.status_code, e.message); raise
        self.total_in += r.usage.input_tokens
        self.total_out += r.usage.output_tokens
        log.info("model=%s latency=%.2fs in=%d out=%d status=%s", self.model, time.time() - t0,
                 r.usage.input_tokens, r.usage.output_tokens, r.status)
        if r.status == "incomplete":
            log.warning("Response truncated (%s) - raise max_tokens", getattr(r.incomplete_details, "reason", "unknown"))
        return r.output_text


if __name__ == "__main__":
    llm = LLMClient()
    print(llm.chat("Give me 3 tips for learning GenAI.", max_tokens=300))
    print(llm.chat("Write a 500-word essay on GPUs.", max_tokens=50))   # forces a truncation warning
    print("Totals:", llm.total_in, "in /", llm.total_out, "out")
