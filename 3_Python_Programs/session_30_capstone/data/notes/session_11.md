title: Working with LLM APIs in Python - Parameters, Streaming & Errors
module: Module 2 - Large Language Models

# Session Overview

Calling an LLM in a notebook is easy. Building an application that calls an LLM thousands of times reliably is engineering. Today we master the API: request and response structure, every important parameter, streaming responses, sending images and PDFs, async concurrency, the batch API, and robust error handling with retries.

## Learning Objectives

- Understand the full request/response structure of a messages API
- Use parameters: model, max output tokens, temperature, top_p, system instructions
- Stream responses token by token for better UX
- Send images and documents (multimodal input)
- Handle errors, rate limits and retries correctly
- Run requests concurrently with async, and use the batch API for bulk jobs
- Build a reusable, production-style LLM client wrapper

## Prerequisites

- Sessions 1, 9, 10
- `pip install openai google-genai python-dotenv`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Why your prototype breaks in production |
| 05:00 - 15:00 | Request & response anatomy | Messages, roles, content blocks, usage, stop reasons |
| 15:00 - 23:00 | Parameters | Sampling, stop sequences, max tokens |
| 23:00 - 30:00 | Streaming & multimodal | Real-time output; images and PDFs |
| 30:00 - 38:00 | Reliability | Errors, retries, rate limits, timeouts |
| 38:00 - 50:00 | Hands-on | Build `01_robust_client_openai.py / 01_robust_client_gemini.py`; async and batch processing |
| 50:00 - 55:00 | Best practices | Secrets, logging, cost tracking |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 12 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Your chatbot demo works perfectly on your laptop. You launch it, 500 users show up, and suddenly: rate-limit errors, timeouts, a user waiting 40 seconds staring at a blank screen, and a surprise bill. Today we fix all of that. By the end you'll have a robust LLM client you can drop into any project.

# Part 2 - Request & Response Anatomy (05:00 - 15:00)

## The request

```
# OpenAI (Responses API)
client.responses.create(
    model="gpt-4.1-mini",                     # which model
    max_output_tokens=1024,                   # hard cap on output length
    instructions="You are a helpful tutor.",  # system prompt: role / rules
    input=[                                   # conversation history
        {"role": "user", "content": "What is an API?"},
        {"role": "assistant", "content": "An API is..."},
        {"role": "user", "content": "Give me an analogy."},
    ],
    temperature=0.7,                          # optional sampling control
)

# Gemini (google-genai)
client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Give me an analogy for an API.",
    config=types.GenerateContentConfig(system_instruction="You are a helpful tutor.",
                                       max_output_tokens=1024, temperature=0.7),
)
```

## The response

```
# OpenAI response (simplified)
{
  "id": "resp_...",
  "model": "gpt-4.1-mini",
  "status": "completed",                      # "incomplete" = cut off (e.g. max_output_tokens)
  "output": [ {"type": "message", "content": [{"type": "output_text", "text": "Think of an API like a waiter..."}]} ],
  "usage": { "input_tokens": 42, "output_tokens": 118 }
}
# In Python: response.output_text, response.status, response.usage
# Gemini: response.text, response.candidates[0].finish_reason (e.g. MAX_TOKENS), response.usage_metadata
```

| Field | Why it matters |
|---|---|
| `output` / `candidates` | A list of items: text, tool calls, reasoning. Use `output_text` / `.text` for the text. |
| `status` / `finish_reason` | OpenAI `completed` or `incomplete` (cut off!); Gemini `STOP` or `MAX_TOKENS` (cut off!) |
| `usage` | Token counts, so you can compute cost and monitor usage |

!! Always check whether the answer was cut off (OpenAI `status == "incomplete"`, Gemini `finish_reason == MAX_TOKENS`). If so, the answer is incomplete. Production apps should detect this and handle it (raise the limit, continue, or warn the user).

# Part 3 - Parameters (15:00 - 23:00)

| Parameter | What it does | Typical values |
|---|---|---|
| `max_output_tokens` | Maximum output tokens | 256-4096 for chat; more for long documents or thinking |
| `temperature` | Randomness of sampling | 0-0.3 extraction/classification; 0.7-1.0 creative |
| `top_p` | Nucleus sampling: sample only from the smallest token set whose probability adds to p | Usually leave default; adjust temperature OR top_p, not both |
| `top_k` (Gemini) | Sample only from the k most likely tokens | Rarely needed |
| `stop_sequences` (Gemini) | Stop generating when this string appears | e.g. `["</answer>"]` |
| `system` | System prompt | Role, rules, context |
| `metadata` | e.g. a user ID for abuse monitoring | Optional |

## How sampling works (recap from Session 2)

1. The model produces logits for every token in the vocabulary.
2. Divide by temperature, softmax into probabilities.
3. Optionally keep only top-k or top-p tokens.
4. Sample one token. Repeat.

**Important:** temperature 0 is *nearly* deterministic, but not guaranteed identical across runs. Don't build systems that depend on exact repeatability.

# Part 4 - Streaming & Multimodal (23:00 - 30:00)

## Streaming

Without streaming, users wait for the entire response. With streaming, text appears as it's generated. **Time to first token** drops from seconds to milliseconds of perceived wait.

```
# 3_Python_Programs/session_11_llm_apis/02_streaming_openai.py
# Gemini version: 02_streaming_gemini.py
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
```

## Sending images

```
# 3_Python_Programs/session_11_llm_apis/03_multimodal_openai.py
# Gemini version: 03_multimodal_gemini.py
import base64
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
b64 = lambda p: base64.standard_b64encode(p.read_bytes()).decode()

# 1. image: sent as a data URL inside an input_image part
img = data_path(__file__, "sales_chart.png")
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    {"type": "input_text", "text": "What trend does this chart show? Give 3 insights."},
    {"type": "input_image", "image_url": f"data:image/png;base64,{b64(img)}"},
]}])
print("CHART:\n", r.output_text)

# 2. PDF: sent as an input_file part
pdf = data_path(__file__, "report.pdf")
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    {"type": "input_file", "filename": "report.pdf", "file_data": f"data:application/pdf;base64,{b64(pdf)}"},
    {"type": "input_text", "text": "Summarize the key financial figures and the 2027 plans."},
]}])
print("\nPDF:\n", r.output_text, f"\n(input tokens: {r.usage.input_tokens} - files cost tokens too)")
```

## Sending PDFs

The OpenAI version above sends the PDF as an `input_file` part. With Gemini, a PDF is just another
`Part` (bytes + MIME type), exactly like the image:

```
# 3_Python_Programs/session_11_llm_apis/03_multimodal_gemini.py
from google.genai import types
pdf = types.Part.from_bytes(data=data_path(__file__, "report.pdf").read_bytes(), mime_type="application/pdf")
r = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(),
                                   contents=[pdf, "Summarize the key financial figures and the 2027 plans."])
print(r.text)
```

Images and PDF pages consume tokens too; large documents can be expensive.

# Part 5 - Reliability (30:00 - 38:00)

## Error types

| HTTP status | Meaning | Action |
|---|---|---|
| 400 | Bad request (invalid params, too long) | Fix your code; don't retry |
| 401 / 403 | Authentication / permission | Check API key; don't retry |
| 429 | Rate limit exceeded | Retry with exponential backoff; respect `retry-after` |
| 500 / 529 | Server error / overloaded | Retry with backoff |
| Timeout / connection error | Network issue | Retry with backoff |

## Exponential backoff with jitter

Wait 1s, 2s, 4s, 8s (plus a little randomness) between retries so thousands of clients don't retry at the same instant. The official SDKs retry automatically (`max_retries`, default 2), and you can configure it:

```
client = openai_client().with_options(max_retries=5, timeout=60.0)          # OpenAI: SDK retries for you
retry = types.HttpRetryOptions(attempts=5, http_status_codes=[429, 500, 503])  # Gemini: see common/config.py
```

## Rate limits

Providers limit **requests per minute** and **tokens per minute** per organization tier. Strategies: queue requests, limit concurrency, spread bulk jobs over time, use the batch API, request higher limits.

# Part 6 - Hands-on: A Production-Style Client (38:00 - 50:00)

```
# 3_Python_Programs/session_11_llm_apis/01_robust_client_openai.py
# Gemini version: 01_robust_client_gemini.py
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
```

## Async: many requests concurrently

```
# 3_Python_Programs/session_11_llm_apis/04_async_concurrency_openai.py
# Gemini version: 04_async_concurrency_gemini.py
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
```

## Batch API: bulk jobs at lower cost

For non-urgent jobs (thousands of documents overnight), the **Batch API** (OpenAI and Gemini both offer one) processes requests asynchronously at a significant discount (around 50%).

```
# OpenAI Batch API: upload a JSONL file of requests, results arrive within 24 h at a discount
import json
with open("batch.jsonl", "w") as f:
    for i, doc in enumerate(documents):
        f.write(json.dumps({"custom_id": f"doc-{i}", "method": "POST", "url": "/v1/responses",
                            "body": {"model": "gpt-4.1-mini", "input": f"Summarize: {doc}"}}) + "\n")
batch_file = client.files.create(file=open("batch.jsonl", "rb"), purpose="batch")
batch = client.batches.create(input_file_id=batch_file.id, endpoint="/v1/responses", completion_window="24h")
print(batch.id, batch.status)     # poll later with client.batches.retrieve(batch.id)
# Gemini offers a similar Batch Mode (client.batches.create) - see the Gemini API docs.
```

# Part 7 - Best Practices (50:00 - 55:00)

- **Secrets:** API keys in environment variables or a secrets manager, never in code or git.
- **Never call the LLM API directly from a browser or mobile app:** the key would be exposed. Use your own backend.
- **Log** model, latency, tokens, stop reason, and errors for every call.
- **Track cost per feature and per user.**
- **Set timeouts.** Don't let requests hang forever.
- **Pin model versions** in production so behavior doesn't change unexpectedly; upgrade deliberately after running evals.
- **Graceful fallback:** on failure, show a friendly message or fall back to another model.

# Part 8 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Responses contain content blocks, a stop reason and usage. Check all three.
- Tune temperature for the task; set max output tokens as a safety cap.
- Stream for better user experience.
- Retry 429/5xx with exponential backoff; never retry 400/401.
- Use async with a semaphore for concurrency and the batch API for bulk discounts.

## Quiz

1. What does an OpenAI `status == "incomplete"` (or Gemini `finish_reason == MAX_TOKENS`) tell you?
2. Which errors should you retry?
3. Why add jitter to backoff?
4. Why should you never call the API directly from frontend JavaScript?
5. When should you use the batch API?

### Answers

1. The response was cut off before the model finished.
2. Rate limits (429), server errors (5xx/overloaded), timeouts and connection errors.
3. To prevent many clients retrying at exactly the same time (a thundering herd).
4. The API key would be visible to anyone using the app.
5. Large, non-urgent workloads where results can arrive later, at lower cost.

## Homework

1. Build `01_robust_client_openai.py / 01_robust_client_gemini.py` and add a cost calculation using current prices.
2. Write an async script that summarizes 20 text files concurrently with a semaphore of 3.
3. Build a streaming CLI chatbot that shows token usage after each reply.

## Next session

> Session 12: Tokens, context windows, prompt caching and cost optimization. How to fit more into the context, manage long conversations, and cut your bill dramatically. See you on MVC!
