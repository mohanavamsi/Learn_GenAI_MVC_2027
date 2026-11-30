# Module 2 Cheat Sheet: Large Language Models (Sessions 7-12)

## How LLMs are made (Session 7)

| Stage | Data | Result |
|---|---|---|
| Pretraining | trillions of tokens of text | **base model**: continues text |
| SFT | thousands of instruction/answer pairs | **instruct model**: follows instructions |
| Preference tuning (RLHF / DPO) | "answer A is better than B" | helpful, harmless, honest |

- Training compute is about **6 × parameters × tokens**. Chinchilla: about 20 training tokens per parameter.
- **Perplexity** = exp(loss): lower means the model is less "surprised".

## Choosing a model (Session 8)
Prototype with a big model, then move down to the smallest one that passes **your own test set**.
Compare quality, latency, cost per call, context length, and privacy (API or local).

## A good prompt (Session 9)

| Part | Example |
|---|---|
| Role | "You are a copywriter for an electronics store." |
| Context and data, in tags | `<product>...</product>`, with long documents first |
| Task + audience | "Write a description for college students." |
| Format and length | "Headline under 10 words, 3 bullets, under 120 words" |
| Escape hatch | "If the information is missing, say so." |

## Advanced prompting (Session 10)
- **Few-shot**: 3-5 varied examples in `<example>` tags.
- **Thinking models**: let them reason; thinking tokens are billed as output.
- **Structured output**: a Pydantic schema gives guaranteed, validated JSON.
- **Chaining**: several small prompts, each easy to check.

## The two SDKs side by side (Session 11)

```
# OpenAI (Responses API)
r = client.responses.create(model=OPENAI_MODEL, instructions=system, input=prompt, max_output_tokens=300)
print(r.output_text, r.usage.input_tokens, r.usage.output_tokens)

# Gemini (google-genai)
r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt,
        config=gemini_config(system_instruction=system, max_output_tokens=300))
print(r.text, r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count)
```

| Need | OpenAI | Gemini |
|---|---|---|
| Streaming | `client.responses.stream(...)` | `client.models.generate_content_stream(...)` |
| JSON with a schema | `client.responses.parse(text_format=Model)` | `response_schema=Model` then `r.parsed` |
| Async | `AsyncOpenAI()` | `client.aio.models...` |
| Image/PDF input | `input_image` / `input_file` parts | `types.Part.from_bytes(data, mime_type)` |

**Robust clients:** retry 429 and 5xx with **exponential backoff and jitter**; never retry 400/401/403. Use timeouts,
log the tokens and latency of every call, and keep keys in `.env`.

## Tokens, context and cost (Session 12)
- **Cost** = input tokens × input price + output tokens × output price (per million tokens).
- **Count before you send**: `tiktoken` (OpenAI) or `client.models.count_tokens` (Gemini).
- **Prompt caching**: put the static part first (system prompt, documents) and the changing question last.
- **Long chats**: summarise old turns and keep the last few word for word.
