title: Tokens, Context Windows, Caching & Cost Optimization
module: Module 2 - Large Language Models

# Session Overview

Every LLM interaction is measured in tokens: what fits in the model's memory, how fast it responds, and how much you pay. Today we master the economics and memory limits of LLMs: counting tokens, understanding context windows, managing long conversations, using prompt caching, and a playbook of techniques that can cut costs by 50-90%.

## Learning Objectives

- Count tokens before sending requests
- Understand context windows, input vs output limits, and the "lost in the middle" effect
- Manage long conversations: truncation, summarization, memory
- Use prompt caching to reduce cost and latency
- Apply a cost-optimization playbook: model choice, routing, batching, output control
- Build a cost dashboard for your app

## Prerequisites

- Sessions 4 and 11
- `pip install openai google-genai python-dotenv`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | A $3,000 surprise bill story |
| 05:00 - 15:00 | Tokens & pricing | Counting, input vs output pricing, cost formula |
| 15:00 - 25:00 | Context windows | Limits, long context, lost in the middle |
| 25:00 - 33:00 | Conversation memory | Sliding windows, summarization, compaction |
| 33:00 - 40:00 | Prompt caching | How it works, when it helps |
| 40:00 - 52:00 | Hands-on | Token counting, caching demo, summarizing memory |
| 52:00 - 55:00 | Optimization playbook | 10 ways to cut cost |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Module 3 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! A developer built a document Q&A bot. Each question sent the entire 200-page manual to the model. Ten thousand questions later: a bill in the thousands of dollars. The fix took one afternoon: caching plus retrieval, and the cost dropped by over 90%. Today you'll learn to think in tokens so this never happens to you.

# Part 2 - Tokens & Pricing (05:00 - 15:00)

## Recap

- 1 token is about 4 English characters, or about 0.75 words.
- Other languages and code often use more tokens per word.
- Images and PDF pages also convert into tokens.

## How pricing works

Providers charge per **million tokens (MTok)**, with separate prices for input and output. **Output tokens typically cost about 3-5x more than input tokens**, because generating is sequential while reading the prompt is parallel.

```
cost = input_tokens  * input_price_per_MTok  / 1,000,000
     + output_tokens * output_price_per_MTok / 1,000,000
```

## Worked example

A support bot: 2,000-token system prompt + 500-token user context, 300-token reply, 50,000 conversations per month. Assume an input price `Pin` and output price `Pout` per MTok.

```
Input  per call  = 2,500 tokens   -> monthly 125M tokens
Output per call  =   300 tokens   -> monthly  15M tokens
Monthly cost     = 125 * Pin + 15 * Pout   (USD, with prices per MTok)
```

!! Plug in the current prices for two model tiers live on screen. The difference between tiers is often 5-15x, which makes the model-choice point vivid.

## Thinking tokens

Extended thinking tokens are billed as output tokens. Turn it on when it helps quality; set budgets thoughtfully.

# Part 3 - Context Windows (15:00 - 25:00)

The **context window** is the maximum number of tokens the model can consider in one request: system prompt + conversation history + documents + the generated output.

| Concept | Meaning |
|---|---|
| Context window | Total tokens the model can attend to (modern models: 200K to 1M+) |
| Max output tokens | Separate cap on how many tokens can be generated per response |
| Effective context | How much the model can *use well*; quality can degrade with very long inputs |

> 200,000 tokens is about 150,000 words, roughly a 500-page book. Impressive, but "fits in context" doesn't mean "free" or "perfectly understood".

## Lost in the middle

Research showed models recall information at the **start and end** of long contexts better than in the middle. Modern models have improved greatly, but best practices remain:

- Put long documents **at the top**, and your question/instructions **at the end**.
- Wrap documents in tags with metadata: `<document source="..." date="...">`.
- Ask the model to quote relevant passages first, then answer.

## Long context vs RAG

| | Stuff everything into context | Retrieve relevant chunks (RAG) |
|---|---|---|
| Simplicity | Very simple | More engineering |
| Cost per query | High (pay for all tokens every time) | Low (only relevant chunks) |
| Data size | Limited by window | Unlimited (millions of documents) |
| Best for | One-off analysis of a few documents | Production Q&A over large knowledge bases |

Sessions 13-15 build RAG in detail.

# Part 4 - Managing Conversation Memory (25:00 - 33:00)

Remember: the model has no memory. Your app resends the history every turn, so **cost grows with every message**: turn 50 resends turns 1-49.

| Strategy | How | Trade-off |
|---|---|---|
| Sliding window | Keep only the last N messages | Simple; forgets early context |
| Token budget | Drop oldest messages until under a token limit | Predictable cost |
| Summarization (compaction) | Replace old turns with a running summary | Keeps key facts; summary can lose details |
| Long-term memory store | Save important facts to a database; retrieve when relevant | Most powerful; most engineering (Session 18) |
| Tool result clearing | Drop large old tool outputs from agent histories | Big savings for agents |

# Part 5 - Prompt Caching (33:00 - 40:00)

Many requests share a large identical **prefix**: the same system prompt, the same document, the same tool definitions. **Prompt caching** lets the provider store the processed prefix and reuse it.

- **Automatic:** OpenAI and Gemini 2.5 cache long repeated prefixes for you (Gemini also offers explicit caches).
- **Cache read:** later requests pay a discounted price (often 50-90% off) for the cached portion, and get a faster time-to-first-token.
- **Time to live:** caches expire after a few minutes of inactivity (with longer options available).
- **Requirement:** the cached prefix must be **byte-for-byte identical**. Put static content first and dynamic content last.

```
[ tools ][ system prompt ][ big document ]  <- static, cached
[ conversation so far ][ new question ]     <- dynamic
```

!! Common bug: putting a timestamp or user name at the top of the system prompt. It changes every request, so the cache never hits. Move dynamic values to the end.

# Part 6 - Hands-on (40:00 - 52:00)

## Demo 1: Count tokens before sending

```
# 3_Python_Programs/session_12_tokens_context_cost/01_count_tokens_openai.py
# Gemini version: 01_count_tokens_gemini.py
import tiktoken
from common.config import data_path

enc = tiktoken.get_encoding("o200k_base")
manual = data_path(__file__, "manual.txt").read_text(encoding="utf-8")
n = len(enc.encode(manual))
print(f"manual.txt = {n} tokens")

BUDGET = 3000
if n > BUDGET:
    trimmed = enc.decode(enc.encode(manual)[:BUDGET])      # keep the first BUDGET tokens
    print(f"Over budget - trimmed to {len(enc.encode(trimmed))} tokens")

PRICE_IN = 0.40     # USD per 1M input tokens - put the current price for your model here
print(f"Cost to send it once: ${n * PRICE_IN / 1e6:.5f};  10,000 times: ${n * PRICE_IN / 1e6 * 10000:.2f}")
```

Use this to reject or trim oversized inputs before you pay for them.

## Demo 2: Prompt caching

```
# 3_Python_Programs/session_12_tokens_context_cost/02_prompt_caching_openai.py
# Gemini version: 02_prompt_caching_gemini.py
import time
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
manual = data_path(__file__, "manual.txt").read_text(encoding="utf-8")
SYSTEM = "You answer questions using only the manual.\n<manual>\n" + manual + "\n</manual>"   # identical every call


def ask(question):
    t0 = time.time()
    r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=question, max_output_tokens=200)
    u = r.usage
    print(f"{time.time() - t0:5.2f}s | input={u.input_tokens} cached={u.input_tokens_details.cached_tokens} | {question}")
    return r.output_text


print(ask("How do I reset the device?"))
ask("What is the warranty period?")
ask("How long does charging take?")
```

Show on camera how `cached_tokens` (OpenAI) jumps on the second call and latency drops. The Gemini version prints `cached_content_token_count` instead.

## Demo 3: Summarizing memory

```
# 3_Python_Programs/session_12_tokens_context_cost/03_memory_compaction_openai.py
# Gemini version: 03_memory_compaction_gemini.py
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
MAX_MESSAGES = 8
summary, history = "", []


def compact():
    global summary, history
    old, history = history[:-4], history[-4:]
    text = "\n".join(f"{m['role']}: {m['content']}" for m in old)
    summary = client.responses.create(model=OPENAI_MODEL, max_output_tokens=300, input=(
        f"Previous summary:\n{summary}\n\nNew turns:\n{text}\n\n"
        "Update the summary. Keep facts about the user, decisions and open questions.")).output_text
    print(f"\n[compacted {len(old)} messages into a summary]")


while (q := input("\nYou: ").strip()) not in ("", "quit"):
    history.append({"role": "user", "content": q})
    r = client.responses.create(model=OPENAI_MODEL, max_output_tokens=400, input=history,
                                instructions=f"You are a helpful assistant.\n<conversation_summary>{summary}</conversation_summary>")
    history.append({"role": "assistant", "content": r.output_text})
    print("Bot:", r.output_text, f"\n[input tokens: {r.usage.input_tokens}]")
    if len(history) > MAX_MESSAGES:
        compact()
```

# Part 7 - Cost Optimization Playbook (52:00 - 55:00)

1. **Right-size the model:** use small models for simple tasks.
2. **Route:** a cheap classifier decides which model handles each request.
3. **Cache** static prefixes (system prompts, documents, tool definitions).
4. **Retrieve, don't stuff:** send relevant chunks instead of whole documents.
5. **Control output length:** ask for concise answers; output tokens are the expensive ones.
6. **Batch** non-urgent work for discounts.
7. **Compact conversations** and clear stale tool results.
8. **Cache full responses** in your own database for repeated identical questions.
9. **Trim prompts:** remove redundant instructions and examples that don't improve evals.
10. **Measure everything:** tokens and cost per feature, per user, per day.

# Part 8 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Cost = input tokens x input price + output tokens x output price; output is pricier.
- The context window covers everything: system, history, documents and output.
- Put documents first and questions last; tag documents.
- Conversation cost grows each turn; use windows, summaries or memory stores.
- Prompt caching gives big savings on repeated prefixes; keep the prefix identical.

## Quiz

1. Why do output tokens cost more than input tokens?
2. What is the "lost in the middle" effect?
3. Why does a chatbot get more expensive as the conversation gets longer?
4. What must be true for a prompt cache hit?
5. Name three cost-reduction techniques.

### Answers

1. Output is generated one token at a time sequentially; input is processed in parallel.
2. Models tend to recall information in the middle of long contexts less reliably than at the beginning or end.
3. The whole history is resent with each request, so input tokens grow every turn.
4. The cached prefix must be byte-for-byte identical to a recently cached prefix.
5. Any three: smaller models, routing, caching, RAG, shorter outputs, batch API, compaction.

## Homework

1. Calculate the monthly cost of a chatbot idea of yours using current pricing.
2. Run the caching demo and record latency and token numbers for 3 calls.
3. Add a token budget (e.g. 4,000 tokens of history) to your Session 11 chatbot.

## Next session

> Module 2 done! Module 3 is where we build real applications. Session 13: Embeddings and vector databases, the technology behind semantic search, recommendations and RAG. See you on MVC!
