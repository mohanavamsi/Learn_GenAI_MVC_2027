"""
Session 29 - New in 2027 - Tracing an LLM app with OpenTelemetry (observability, LLMOps).

Logs tell you THAT something happened; a trace shows the whole journey of ONE request as a tree of
timed steps called "spans": retrieve -> call the model -> check the answer. When a user says
"the bot was slow / wrong", the trace shows which step was slow and exactly what the model saw.

OpenTelemetry (OTel) is the open standard for traces. Its "GenAI semantic conventions" give LLM
calls standard attribute names (gen_ai.request.model, gen_ai.usage.input_tokens ...), so tools such
as Langfuse, Arize Phoenix, Grafana or Datadog all understand them.

Here we print the spans as a tree in the terminal - no account or server needed.
To send the SAME spans to a dashboard, replace TreePrinter() with an OTLP exporter (see the end of this file).

Run:      python 03_tracing_otel.py                     (Gemini, 1 request)
          python 03_tracing_otel.py --provider openai
Expected: the answer, then a tree of spans with durations, model name and token counts.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import argparse
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


# ---------- STEP 1: where finished spans go. This one prints a tree at the end. ----------
class TreePrinter(SpanExporter):
    def __init__(self):
        self.spans = []

    def export(self, spans):                     # OTel calls this every time a span finishes
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def print_tree(self):
        children = {}
        for s in self.spans:
            children.setdefault(s.parent.span_id if s.parent else None, []).append(s)

        def show(span, depth):
            ms = (span.end_time - span.start_time) / 1e6
            attrs = ", ".join(f"{k}={v}" for k, v in span.attributes.items() if k.startswith(("gen_ai.", "app.")))
            print(f"{'   ' * depth}- {span.name:28} {ms:8.1f} ms   {attrs}")
            for child in sorted(children.get(span.context.span_id, []), key=lambda c: c.start_time):
                show(child, depth + 1)

        print("\nTRACE (one request, every step timed):")
        for root in children.get(None, []):
            show(root, 0)


printer = TreePrinter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(printer))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("mvc.genai.course")

DOCS = ["Full-time employees receive 24 days of paid leave per calendar year.",
        "Unused leave of up to 10 days may be carried forward to the next year.",
        "Expense claims must be submitted within 30 days."]


# ---------- STEP 2: the app, with a span around every step ----------
def retrieve(question):
    with tracer.start_as_current_span("retrieve") as span:
        words = set(question.lower().split())
        hits = [d for d in DOCS if words & set(d.lower().replace(".", "").split())]
        span.set_attribute("app.retrieved_chunks", len(hits))
        return hits


def call_llm(provider_name, prompt):
    """One LLM call, recorded with the OTel GenAI attribute names."""
    if provider_name == "openai":
        from common.config import openai_client, OPENAI_MODEL as model
    else:
        from common.config import gemini_client, gemini_config, GEMINI_MODEL as model
    with tracer.start_as_current_span(f"chat {model}") as span:          # naming rule: "{operation} {model}"
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", "openai" if provider_name == "openai" else "gcp.gemini")
        span.set_attribute("gen_ai.request.model", model)
        if provider_name == "openai":
            r = openai_client().responses.create(model=model, input=prompt, max_output_tokens=200)
            text, tokens_in, tokens_out = r.output_text or "", r.usage.input_tokens, r.usage.output_tokens
        else:
            r = gemini_client().models.generate_content(model=model, contents=prompt,
                                                        config=gemini_config(max_output_tokens=200))
            text = r.text or ""
            tokens_in, tokens_out = r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count or 0
        span.set_attribute("gen_ai.usage.input_tokens", tokens_in)
        span.set_attribute("gen_ai.usage.output_tokens", tokens_out)
        return text


def answer(provider_name, question):
    with tracer.start_as_current_span("handle_question") as span:      # the root span = the whole request
        span.set_attribute("app.question_chars", len(question))
        context = "\n".join(retrieve(question))
        reply = call_llm(provider_name, f"<documents>\n{context}\n</documents>\nAnswer briefly using only the documents.\n"
                                        f"Question: {question}")
        with tracer.start_as_current_span("check_answer") as check:      # a cheap guardrail, traced too
            check.set_attribute("app.answer_mentions_number", any(ch.isdigit() for ch in reply))
        return reply


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    provider_name = args.parse_args().provider
    print("ANSWER:", answer(provider_name, "How many paid leave days do full-time employees get?"))
    printer.print_tree()

# ---------- Sending traces to a dashboard instead of the terminal ----------
# pip install opentelemetry-exporter-otlp, then replace SimpleSpanProcessor(printer) above with:
#   from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
#   from opentelemetry.sdk.trace.export import BatchSpanProcessor
#   provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint="<your collector>/v1/traces")))
# Langfuse, Arize Phoenix (runs locally: pip install arize-phoenix) and most APM tools accept OTLP.
