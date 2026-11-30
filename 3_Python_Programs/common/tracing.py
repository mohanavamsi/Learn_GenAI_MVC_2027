"""
Shared tracing helpers (Session 29) - see every step of a request: what ran, how long it took, tokens and cost.

    from common.tracing import tracer, llm_span, print_trace
    with tracer.start_as_current_span("retrieve"):          # any step you want to time
        ...
    with llm_span("gemini", model) as record:               # one LLM call, with the standard GenAI attributes
        r = client.models.generate_content(...)
        record(r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count)
    print_trace()                                           # the tree of spans, printed in the terminal

Where the spans go:
  * always: kept in memory, and print_trace() shows them as a tree
  * also to a dashboard if OTEL_EXPORTER_OTLP_ENDPOINT is set in .env, for example Arize Phoenix running
    locally (pip install arize-phoenix opentelemetry-exporter-otlp ; phoenix serve ;
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006) or Langfuse.
If OpenTelemetry is not installed (pip install opentelemetry-sdk), every helper quietly does nothing.
"""
import contextlib
import os

# Prices in USD per 1M tokens (input, output). Add YOUR model with the price from the provider's pricing page
# (prices change often) to see app.cost_usd on every LLM span. These two are examples.
PRICES = {"gemini-2.5-flash": (0.30, 2.50), "gpt-4.1-mini": (0.40, 1.60)}

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
    ENABLED = True
except ImportError:                                    # tracing is optional: programs still run without it
    ENABLED = False


if ENABLED:
    class _Collector(SpanExporter):
        """Keeps finished spans in memory so print_trace() can show them as a tree."""

        def __init__(self):
            self.spans = []

        def export(self, spans):
            self.spans.extend(spans)
            del self.spans[:-2000]                     # keep only the latest spans (servers run for days)
            return SpanExportResult.SUCCESS

    _collector = _Collector()
    _provider = TracerProvider()
    _provider.add_span_processor(SimpleSpanProcessor(_collector))
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):       # optional: also send spans to a dashboard
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
                endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT").rstrip("/") + "/v1/traces")))
        except ImportError:
            print("[tracing] pip install opentelemetry-exporter-otlp to send traces to a dashboard")
    trace.set_tracer_provider(_provider)
    tracer = trace.get_tracer("mvc.genai.course")
else:
    class _NoSpan:
        def set_attribute(self, *args): pass
        def record_exception(self, *args): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False

    class _NoTracer:
        def start_as_current_span(self, *args, **kwargs): return _NoSpan()

    tracer = _NoTracer()


def cost_usd(model, tokens_in, tokens_out):
    """Estimated cost of one call, or None if the model has no price in PRICES."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


@contextlib.contextmanager
def llm_span(provider, model, operation="chat"):
    """A span for one LLM call, named and labelled with the OpenTelemetry GenAI conventions.
    Call record(tokens_in, tokens_out) inside the block to add token counts and the estimated cost."""
    with tracer.start_as_current_span(f"{operation} {model}") as span:     # naming rule: "{operation} {model}"
        span.set_attribute("gen_ai.operation.name", operation)
        span.set_attribute("gen_ai.provider.name", "gcp.gemini" if provider == "gemini" else provider)
        span.set_attribute("gen_ai.request.model", model)

        def record(tokens_in, tokens_out):
            span.set_attribute("gen_ai.usage.input_tokens", int(tokens_in or 0))
            span.set_attribute("gen_ai.usage.output_tokens", int(tokens_out or 0))
            cost = cost_usd(model, tokens_in or 0, tokens_out or 0)
            if cost is not None:
                span.set_attribute("app.cost_usd", round(cost, 6))
        yield record


def print_trace(title="TRACE"):
    """Print every finished span as an indented tree with durations and the interesting attributes."""
    if not ENABLED:
        print("(tracing is off: pip install opentelemetry-sdk)")
        return
    spans = _collector.spans
    children = {}
    for s in spans:
        children.setdefault(s.parent.span_id if s.parent else None, []).append(s)

    def show(span, depth):
        ms = (span.end_time - span.start_time) / 1e6
        attrs = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in span.attributes.items()
                          if k.startswith(("gen_ai.usage", "gen_ai.request", "app.")))
        status = "  ERROR" if span.status.status_code.name == "ERROR" else ""
        print(f"{'   ' * depth}- {span.name:30} {ms:9.1f} ms{status}   {attrs}")
        for child in sorted(children.get(span.context.span_id, []), key=lambda c: c.start_time):
            show(child, depth + 1)

    print(f"\n{title}:")
    for root in sorted(children.get(None, []), key=lambda s: s.start_time):
        show(root, 0)
    spans.clear()
