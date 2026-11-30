# Module 6 Cheat Sheet: Production and the Future (Sessions 27-30)

## Evaluation (Session 27)

| Grader | Use for | Example |
|---|---|---|
| Code-based | anything exact | valid JSON? right label? under 80 words? |
| LLM-as-judge | quality, tone, faithfulness | a rubric; reasoning first, then `<verdict>PASS</verdict>` |
| Pairwise judge | A vs B | ask in **both orders** to cancel position bias |
| Humans | calibrating the judge | spot-check 10-20% |

Start with 20-50 real cases and grow to 200. **Every production bug becomes a test case.**
**CI gate:** `01_eval_harness_gemini.py --min-judge 0.8 --min-label 0.8` exits 1 when quality drops, so the build fails.

## Safety and security (Session 28)

| Threat | Defence |
|---|---|
| Prompt injection (direct or hidden in content) | tag untrusted content, screen the input, allowlist output links, least privilege |
| **Lethal trifecta** | never combine private data + untrusted content + a way to send data out without human approval |
| Hallucination | RAG + citations, "say if you don't know", verification steps |
| Bias | counterfactual tests: change only the name, compare the outputs |
| Personal data (PII) | redact it before calling the API (data minimisation) |
| Secrets in prompts | never put them there; the model can be tricked into repeating them |

## Deployment (Session 29)

| Piece | Course example |
|---|---|
| Quick UI | Streamlit: `st.chat_input`, `st.write_stream` |
| Backend API | FastAPI: Pydantic validation, rate limit, SSE streaming, JSON logs, request IDs |
| Package | Docker: build from `3_Python_Programs/`, pass keys with `-e`, keep a `.dockerignore` |
| Ship | Streamlit Cloud, Hugging Face Spaces, Cloud Run, Render... |

**Rule #1: API keys live only on the backend**, never in frontend code or images.

## LLMOps: what to watch

| Category | Metrics |
|---|---|
| Speed | time to first token, p50/p95 latency |
| Cost | tokens and dollars per request, user, feature; cache hit rate |
| Quality | thumbs up/down, judge scores on sampled traffic |
| Safety | flagged inputs, injection attempts, refusals |

**Tracing (OpenTelemetry):** one request becomes a tree of timed spans (`retrieve`, `chat <model>`, `execute_tool ...`)
with `gen_ai.*` attributes (model, tokens) and the cost. `common/tracing.py` prints the tree; set
`OTEL_EXPORTER_OTLP_ENDPOINT` to see it in Arize Phoenix or Langfuse. Version every prompt and log its ID.

## Capstone recipe (Session 30)
1. Pick a real problem and real users. 2. Get the data right (chunking, metadata). 3. Hybrid retrieval.
4. Tools for actions. 5. Structured outputs. 6. Offline evals **before** spending tokens. 7. Safety: notes are
data, not instructions. 8. A UI, then deploy. 9. A README with a demo, architecture and eval results.
