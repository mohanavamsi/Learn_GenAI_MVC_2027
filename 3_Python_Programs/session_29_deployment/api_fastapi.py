"""
Session 29 - Part 4 - Production-style FastAPI backend with SSE streaming.

Features: Pydantic validation, per-client rate limit, structured JSON logs (request id, prompt version,
latency, tokens), friendly errors, provider chosen by the PROVIDER env var (openai / gemini),
and an OpenTelemetry span per request (common/tracing.py): set OTEL_EXPORTER_OTLP_ENDPOINT to see
every request in a dashboard such as Arize Phoenix or Langfuse.

Run:  uvicorn api_fastapi:app --reload        docs at http://localhost:8000/docs
Test: curl -N -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
           -d '{"messages": [{"role": "user", "content": "What is RAG?"}]}'
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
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
