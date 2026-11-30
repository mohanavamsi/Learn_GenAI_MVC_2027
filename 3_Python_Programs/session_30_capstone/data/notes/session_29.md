title: Deploying GenAI Apps - Streamlit, FastAPI, Docker & LLMOps
module: Module 6 - Production & the Future

# Session Overview

An app on your laptop helps one person; a deployed app helps thousands. Today we take a GenAI app from notebook to production: a **Streamlit** chat UI for fast demos, a **FastAPI** backend with streaming for real products, **Docker** for packaging, cloud deployment options, and **LLMOps**: configuration, monitoring, cost control, prompt versioning and continuous evaluation.

## Learning Objectives

- Build a streaming chat UI with Streamlit
- Build a production-style FastAPI backend with streaming (SSE), validation and error handling
- Containerize the app with Docker and manage secrets safely
- Choose a deployment target: Streamlit Community Cloud, Hugging Face Spaces, Render/Railway, Cloud Run, AWS, Azure
- Apply LLMOps: logging, tracing, metrics, prompt versioning, evals in CI, cost controls
- Plan for scale: caching, rate limiting, queues, fallbacks

## Prerequisites

- Sessions 11, 12, 14, 27
- `pip install streamlit fastapi uvicorn openai google-genai pydantic`; Docker Desktop installed

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | From notebook to a public URL |
| 05:00 - 10:00 | Architecture | Frontend, backend, LLM, data stores, observability |
| 10:00 - 22:00 | Streamlit | Streaming chat UI in ~40 lines |
| 22:00 - 35:00 | FastAPI | Streaming API backend, validation, rate limits |
| 35:00 - 41:00 | Docker & deployment | Dockerfile, secrets, cloud options |
| 41:00 - 55:00 | LLMOps & observability | Tracing a RAG app and an agent (hands-on), monitoring, prompt versioning, CI evals, cost |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 30 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! We've built RAG apps, agents and multimodal tools, but all on our laptops. Today we ship. By the end of this session, you'll have a chat app with a real web interface, a production-style API, packaged in Docker, ready to deploy to the cloud. And we'll set up the monitoring that keeps it healthy once real users arrive.

# Part 2 - Architecture (05:00 - 10:00)

```
 [Browser / mobile app]
          |  HTTPS
 [Frontend: Streamlit / React / Next.js]
          |
 [Backend API: FastAPI]  -- auth, rate limits, validation, prompt templates, logging
     |         |          |
 [LLM API]  [Vector DB]  [App DB / cache (Postgres, Redis)]
     |
 [Observability: traces, metrics, evals, cost dashboards]
```

**Rule #1:** API keys live only on the backend, never in frontend code.

# Part 3 - Streamlit Chat UI (10:00 - 22:00)

```
# 3_Python_Programs/session_29_deployment/app_streamlit.py
import streamlit as st
from common.config import OPENAI_MODEL, GEMINI_MODEL

SYSTEM = "You are a friendly GenAI tutor. Explain simply, with an analogy when useful."
st.set_page_config(page_title="MVC GenAI Tutor", page_icon="🎓")
st.title("🎓 MVC GenAI Tutor")
st.caption("Ask anything about the Learning Generative AI in 30 Sessions course")

with st.sidebar:
    provider = st.radio("Provider", ["Gemini", "OpenAI"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    st.chat_message(m["role"]).markdown(m["content"])


def stream_reply(history):
    """Yield text pieces as they arrive (st.write_stream displays them live)."""
    if provider == "OpenAI":
        from common.config import openai_client
        with openai_client().responses.stream(model=OPENAI_MODEL, instructions=SYSTEM, input=history,
                                              temperature=temperature) as s:
            for event in s:
                if event.type == "response.output_text.delta":
                    yield event.delta
    else:
        from google.genai import types
        from common.config import gemini_client, gemini_config
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in history]
        for chunk in gemini_client().models.generate_content_stream(
                model=GEMINI_MODEL, contents=contents,
                config=gemini_config(system_instruction=SYSTEM, temperature=temperature)):
            yield chunk.text or ""


if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)
    with st.chat_message("assistant"):
        reply = st.write_stream(stream_reply(st.session_state.messages[-20:]))   # cap history length
    st.session_state.messages.append({"role": "assistant", "content": reply})
```

Add your RAG retrieval from Session 14 before the model call to turn this into a "chat with the course notes" app.

!! Streamlit is perfect for demos, internal tools and prototypes. For public products with many users, custom UX and authentication, pair a FastAPI backend with a JavaScript frontend.

# Part 4 - FastAPI Backend (22:00 - 35:00)

```
# 3_Python_Programs/session_29_deployment/api_fastapi.py
import json, logging, os, time, uuid
from collections import defaultdict
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from common.config import OPENAI_MODEL, GEMINI_MODEL
from common.tracing import tracer

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("api")
app = FastAPI(title="MVC GenAI API")
PROVIDER = os.getenv("PROVIDER", "gemini")
PROMPT_VERSION = "tutor-v3"
SYSTEM_PROMPTS = {"tutor-v3": "You are a friendly GenAI tutor. Explain simply and accurately."}


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=8000)              # blocks huge inputs


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)


WINDOW, LIMIT, hits = 60, 20, defaultdict(list)        # 20 requests/minute per client (use Redis in production)


def rate_limit(key):
    now = time.time()
    hits[key] = [t for t in hits[key] if now - t < WINDOW]
    if len(hits[key]) >= LIMIT:
        raise HTTPException(429, "Too many requests, please slow down.")
    hits[key].append(now)


def stream_tokens(messages):
    """Yield (text, usage_dict_or_None) from the chosen provider."""
    system = SYSTEM_PROMPTS[PROMPT_VERSION]
    if PROVIDER == "openai":
        from common.config import openai_client
        with openai_client().responses.stream(model=OPENAI_MODEL, instructions=system, input=messages) as s:
            for e in s:
                if e.type == "response.output_text.delta":
                    yield e.delta, None
            u = s.get_final_response().usage
            yield "", {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}
    else:
        from google.genai import types
        from common.config import gemini_client, gemini_config
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
                    for m in messages]
        usage = None
        for chunk in gemini_client().models.generate_content_stream(model=GEMINI_MODEL, contents=contents,
                                                                    config=gemini_config(system_instruction=system)):
            usage = chunk.usage_metadata or usage
            yield chunk.text or "", None
        final_usage = {"input_tokens": usage.prompt_token_count, "output_tokens": usage.candidates_token_count} if usage else {}
        yield "", final_usage


@app.get("/health")
def health():
    return {"status": "ok", "provider": PROVIDER, "prompt_version": PROMPT_VERSION}


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    rate_limit(request.client.host if request.client else "unknown")   # client can be missing behind some proxies
    request_id = str(uuid.uuid4())

    def events():
        t0, usage = time.time(), {}
        # one span per request; started and ended by hand because a streamed reply runs across many steps
        span = tracer.start_span("stream_reply") if hasattr(tracer, "start_span") else None
        if span:
            span.set_attribute("app.request_id", request_id)
            span.set_attribute("gen_ai.request.model", OPENAI_MODEL if PROVIDER == "openai" else GEMINI_MODEL)
            span.set_attribute("app.prompt_version", PROMPT_VERSION)
        try:
            for text, u in stream_tokens([m.model_dump() for m in req.messages]):
                if text:
                    yield f"data: {json.dumps({'text': text})}\n\n"
                usage = u or usage
            log.info(json.dumps({"request_id": request_id, "provider": PROVIDER, "prompt_version": PROMPT_VERSION,
                                 "latency_s": round(time.time() - t0, 2), **usage}))
            if span:
                for key, value in usage.items():                 # input_tokens / output_tokens
                    span.set_attribute(f"gen_ai.usage.{key}", value)
            yield "data: [DONE]\n\n"
        except Exception as e:                                   # details in logs, friendly message to users
            log.error(json.dumps({"request_id": request_id, "error": str(e)[:300]}))
            if span:
                span.record_exception(e)
            yield f"data: {json.dumps({'error': 'The AI service is busy. Please try again.'})}\n\n"
        finally:
            if span:
                span.end()

    return StreamingResponse(events(), media_type="text/event-stream", headers={"X-Request-ID": request_id})
```

## Test it

```
curl -N -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "What is RAG in one paragraph?"}]}'
```

FastAPI also auto-generates interactive docs at `http://localhost:8000/docs`.

## What this backend demonstrates

- **Validation** with Pydantic (lengths, roles, message count): blocks abuse and huge inputs.
- **Server-Sent Events (SSE) streaming** for responsive UIs.
- **Rate limiting** per client.
- **Structured JSON logs** with request ID, prompt version, latency, tokens, stop reason.
- **Graceful errors:** friendly messages; details stay in logs.
- **Config via environment variables** (model name, keys).

# Part 5 - Docker & Deployment (35:00 - 41:00)

```
# 3_Python_Programs/session_29_deployment/Dockerfile
# Session 29 - Package the API. Build from the 3_Python_Programs/ folder so common/ is included:
#   docker build -f session_29_deployment/Dockerfile -t mvc-genai-api .
#   docker run -p 8000:8000 -e GEMINI_API_KEY=$GEMINI_API_KEY mvc-genai-api
FROM python:3.12-slim
WORKDIR /app
COPY session_29_deployment/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common/ common/
COPY session_29_deployment/api_fastapi.py .
ENV PORT=8000
CMD ["sh", "-c", "uvicorn api_fastapi:app --host 0.0.0.0 --port ${PORT}"]
```

```
# 3_Python_Programs/session_29_deployment/requirements.txt
fastapi
uvicorn[standard]
openai
google-genai
pydantic
python-dotenv
```

```
docker build -f session_29_deployment/Dockerfile -t mvc-genai-api .     # run from 3_Python_Programs/
docker run -p 8000:8000 -e GEMINI_API_KEY=$GEMINI_API_KEY -e PROVIDER=gemini mvc-genai-api
```

A `.dockerignore` in the build folder (`3_Python_Programs/.dockerignore`) lists `.env`, `.venv`, `__pycache__`, `.git` and the generated databases, so secrets and junk never enter the image. Docker only reads it from the folder you build in.

## Deployment options

| Option | Good for | Notes |
|---|---|---|
| Streamlit Community Cloud | Streamlit demos | Free tier; connect GitHub; secrets in the dashboard |
| Hugging Face Spaces | Demos (Streamlit, Gradio, Docker) | Free CPU tier; great for portfolio projects |
| Render / Railway / Fly.io | Small production apps | Simple Docker deploys; managed HTTPS |
| Google Cloud Run | Serverless containers | Scales to zero; pay per use |
| AWS (App Runner, ECS, Lambda) + Bedrock | Enterprise AWS shops | Use Bedrock to access models inside AWS |
| Azure Container Apps + AI Foundry | Enterprise Azure shops | Integrated identity and compliance |
| Vercel / Netlify | JS frontends | Pair with a backend API |

## Secrets management

Use the platform's secret store (environment variables in the dashboard, cloud secret managers). Never bake keys into images or commit them to git. Rotate keys if exposed.

# Part 6 - LLMOps & Observability (41:00 - 55:00)

## What to monitor

| Category | Metrics |
|---|---|
| Performance | Latency (time to first token, total), p50/p95/p99, error rates by type |
| Cost | Tokens and dollars per request, per user, per feature, per day; cache hit rate |
| Quality | User feedback (thumbs, edits, retries), LLM-judge scores on sampled traffic, escalation rate |
| Safety | Flagged inputs/outputs, injection attempts, refusal rate |
| Usage | Active users, requests per user, popular intents |

## Prompt and model versioning

- Store prompts in version control with an ID (like `tutor-v3`); log the ID with every request.
- Pin model versions; upgrade only after running evals.
- Roll out changes gradually (feature flags, A/B tests); keep rollback easy.

## Observability: tracing every request (hands-on)

Logs tell you THAT something happened; a **trace** shows the whole journey of ONE request as a tree of timed
steps called **spans**: retrieve -> call the model -> check the answer. When a user says "the bot was slow" or
"the answer was wrong", the trace shows which step was slow and exactly what the model saw.

**OpenTelemetry** is the open standard for traces. Its **GenAI semantic conventions** give LLM calls standard
attribute names (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`), so Langfuse,
Arize Phoenix, Grafana and Datadog all understand the same data.

The course's helpers live in `common/tracing.py`: `tracer` for any step, `llm_span()` for an LLM call with the
GenAI attributes and an estimated cost, and `print_trace()` to show the tree in the terminal, no account needed.

**Demo 1: trace the real Session 14 RAG app** (`03_tracing_otel.py`)

```
with tracer.start_as_current_span("handle_question"):                # root span = the whole request
    with tracer.start_as_current_span("retrieve") as span:            # which chunks did the model see?
        hits = retrieve(question)
        span.set_attribute("app.sources", ", ".join(f"{m['source']} p.{m['page']}" for _, m, _ in hits))
    with llm_span("gemini", model) as record:                         # span named "chat <model>"
        r = client.models.generate_content(model=model, contents=prompt, config=...)
        record(r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count)
```

```
- handle_question                    925.0 ms   question=What is the CEO's salary?
   - retrieve                         20.6 ms   chunks=4, sources=HR_Handbook.pdf p.2, ..., best_distance=0.834
   - chat gemini-3.5-flash-lite      904.1 ms   input_tokens=448, output_tokens=10
   - check_answer                      0.0 ms   has_citation=False, said_not_found=True
```

`best_distance=0.834` tells the story: nothing relevant was retrieved, so the model correctly said it couldn't find it.

**Demo 2: trace an agent** (`04_trace_agent_gemini.py`, the Session 17 tool loop with spans added)

```
- agent_run                         2442.8 ms   steps=2
   - step 1                         1541.7 ms
      - chat gemini-3.5-flash-lite   748.8 ms   input_tokens=240, output_tokens=42
      - execute_tool calculator        0.1 ms   args={'expression': '(31 - 24) * 1.8'}
      - execute_tool get_weather     791.7 ms  ERROR   args={'city': 'Hyderabad'}
   - step 2                          897.8 ms
      - chat gemini-3.5-flash-lite   897.7 ms   input_tokens=419, output_tokens=55
```

One question took two model calls and two tools; the weather tool failed (an ERROR span) and the agent recovered.
Input tokens grow at every step because the whole history is resent: exactly where agent costs come from.

**Demo 3: the API** - `api_fastapi.py` now creates a span for every request (request ID, model, tokens).

**See it in a dashboard:** `pip install arize-phoenix opentelemetry-exporter-otlp`, run `phoenix serve`, put
`OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006` in `.env`, run any traced program, and open
http://localhost:6006. Langfuse and most monitoring tools accept the same OTLP data.

!! Run Demo 2 live and point at each span: "how many calls did one question need, which step was slow, what failed?" Those are the questions production users will ask you.

## Evals in CI/CD

```
# 3_Python_Programs/session_29_deployment/github_evals_workflow.yml
# Session 29 - Copy to .github/workflows/evals.yml: run the eval suite on every pull request.
name: evals
on: [pull_request]
jobs:
  evals:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      # the eval only needs the basic packages (installs in seconds instead of minutes)
      - run: pip install -r 3_Python_Programs/requirements-basic.txt
      # --min-judge / --min-label: the build FAILS if the latest prompt version scores below these
      - run: python 3_Python_Programs/session_27_evaluation/01_eval_harness_gemini.py --min-judge 0.8 --min-label 0.8
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

The build fails if quality drops below the thresholds: with `--min-judge 0.8 --min-label 0.8` the eval harness (Session 27) exits with code 1 when the latest prompt version scores lower, and GitHub marks the pull request red.

## Scaling and resilience checklist

- **Caching:** prompt caching for static prefixes; response caching for repeated questions.
- **Rate limiting & quotas:** per user and global; protect your budget.
- **Queues:** for long jobs (document processing), use background workers and the batch API.
- **Timeouts and retries** with backoff (Session 11).
- **Fallbacks:** secondary model or provider when the primary is down or overloaded.
- **Budget alerts:** daily spend alerts; hard caps per user.
- **Data retention:** expire logs; anonymize personal data.

!! Show a simple dashboard: tokens per day, cost per day, p95 latency and thumbs-up rate. Langfuse (open source) gives this quickly; Grafana works if you already use it.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Streamlit is the fastest way to a demo UI; FastAPI is a solid production backend.
- Stream responses (SSE), validate inputs, rate-limit, log structured events.
- Docker packages your app; secrets come from the environment, never the image.
- LLMOps = monitoring latency, cost, quality and safety + prompt versioning + evals in CI.
- Plan for failure: timeouts, retries, fallbacks, budgets.

## Quiz

1. Why must the API key stay on the backend?
2. What does SSE streaming improve?
3. What should you log for each LLM request?
4. Why version prompts and log the version?
5. Name three ways to keep costs under control in production.

### Answers

1. Frontend code is visible to users; anyone could steal and abuse the key.
2. Perceived latency: users see tokens as they're generated.
3. Request ID, prompt version, model, latency, input/output tokens, stop reason, errors (plus user feedback when available).
4. To trace quality changes to specific prompt changes, compare versions, and roll back.
5. Any three: caching, rate limits/quotas, right-sized models, output length control, batch API, budget alerts.

## Homework

1. Deploy the Streamlit app to Streamlit Community Cloud or Hugging Face Spaces and share the link.
2. Containerize the FastAPI backend and run it locally with Docker.
3. Add Langfuse (or similar) tracing and view your first production-style dashboard.

## Next session

> The final session! Session 30: Capstone project. We plan and build a complete GenAI application combining everything from the series, then talk career roadmap and the future of generative AI. See you on MVC!
