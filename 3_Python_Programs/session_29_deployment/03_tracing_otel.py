"""
Session 29 - Part 6 - Tracing your RAG app with OpenTelemetry (observability, LLMOps).

Logs tell you THAT something happened; a trace shows the whole journey of ONE request as a tree of
timed steps called "spans": retrieve -> call the model -> check the answer. When a user says
"the bot was slow / wrong", the trace shows which step was slow, which chunks the model saw, and the cost.

OpenTelemetry (OTel) is the open standard for traces. Its "GenAI semantic conventions" give LLM calls
standard attribute names (gen_ai.request.model, gen_ai.usage.input_tokens ...), so Langfuse, Arize Phoenix,
Grafana and Datadog all understand the same data. The helpers live in common/tracing.py.

This traces the REAL Session 14 RAG app (same retriever, same PDFs).
Dashboard instead of terminal: see common/tracing.py (set OTEL_EXPORTER_OTLP_ENDPOINT, e.g. for Phoenix).

Run:      python 03_tracing_otel.py                     (Gemini, 1 request per question)
          python 03_tracing_otel.py --provider openai
Expected: two answers, then one trace tree per question with durations, chunk sources, tokens and cost.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import argparse
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics"))
from rag_index import SYSTEM, format_context, retrieve          # the Session 14 RAG pipeline
from common.tracing import llm_span, print_trace, tracer


# STEP 1: each step of the app gets its own span
def traced_retrieve(question):
    with tracer.start_as_current_span("retrieve") as span:
        hits = retrieve(question)
        span.set_attribute("app.chunks", len(hits))
        span.set_attribute("app.sources", ", ".join(f"{m['source']} p.{m['page']}" for _, m, _ in hits))
        span.set_attribute("app.best_distance", round(min(d for _, _, d in hits), 3))
        return hits


def traced_generate(provider, question, hits):
    prompt = f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {question}"
    if provider == "openai":
        from common.config import openai_client, OPENAI_MODEL as model
        with llm_span("openai", model) as record:                       # STEP 2: the LLM call span
            r = openai_client().responses.create(model=model, instructions=SYSTEM, input=prompt, max_output_tokens=300)
            record(r.usage.input_tokens, r.usage.output_tokens)
            return r.output_text or ""
    from common.config import gemini_client, gemini_config, GEMINI_MODEL as model
    with llm_span("gemini", model) as record:
        r = gemini_client().models.generate_content(model=model, contents=prompt,
                                                    config=gemini_config(system_instruction=SYSTEM, max_output_tokens=300))
        record(r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count)
        return r.text or ""


def answer(provider, question):
    with tracer.start_as_current_span("handle_question") as span:      # the root span = the whole request
        span.set_attribute("app.question", question)
        hits = traced_retrieve(question)
        reply = traced_generate(provider, question, hits)
        with tracer.start_as_current_span("check_answer") as check:      # STEP 3: a guardrail, traced too
            check.set_attribute("app.has_citation", "[" in reply)
            check.set_attribute("app.said_not_found", "couldn't find" in reply.lower())
        return reply


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    provider = args.parse_args().provider
    for q in ["How many paid leave days do employees get?", "What is the CEO's salary?"]:
        print(f"\nQ: {q}\nA: {answer(provider, q)}")
        print_trace(f"TRACE for {q!r}")
