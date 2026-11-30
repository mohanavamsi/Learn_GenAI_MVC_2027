"""
Session 29 - Part 6 - Tracing an AGENT: one span per step and per tool call (Gemini).

Agents are the hardest apps to debug: the model decides how many steps to take and which tools to call.
A trace answers the questions you will get in production:
  * How many model calls did this one question need?  What did each cost?
  * Which tool was slow?  Which tool FAILED, and did the agent recover?
This is the Session 17 tool loop (same tools.py) with spans added - nothing else changes.

Run:      python 04_trace_agent_gemini.py      (about 3-6 requests; uses ../session_17_tool_use/tools.py)
Expected: the answer, then a trace: agent_run -> step 1 -> chat <model> + execute_tool ... with tokens and cost.
          The weather tool needs internet access to open-meteo.com; if it fails you will see an ERROR span.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "session_17_tool_use"))
from tools import IMPL, SCHEMAS                                     # the Session 17 tools
from common.config import gemini_client, gemini_config, GEMINI_MODEL
from common.tracing import llm_span, print_trace, tracer

client = gemini_client()
CONFIG = gemini_config(tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**s) for s in SCHEMAS])],
                       automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))


def run_tool(call):
    """One span per tool call - errors are recorded on the span AND returned to the model."""
    with tracer.start_as_current_span(f"execute_tool {call.name}") as span:
        span.set_attribute("gen_ai.tool.name", call.name)
        span.set_attribute("app.args", str(dict(call.args or {})))
        try:
            return {"result": IMPL[call.name](**(call.args or {}))}
        except Exception as e:
            span.record_exception(e)
            if hasattr(span, "set_status"):                         # mark the span red in the trace
                from opentelemetry.trace import Status, StatusCode
                span.set_status(Status(StatusCode.ERROR, str(e)[:100]))
            return {"error": str(e)}


def run(question, max_steps=6):
    with tracer.start_as_current_span("agent_run") as root:             # STEP 1: the root span
        root.set_attribute("app.question", question)
        contents = [types.Content(role="user", parts=[types.Part(text=question)])]
        for step in range(1, max_steps + 1):
            with tracer.start_as_current_span(f"step {step}"):          # STEP 2: one span per loop turn
                with llm_span("gemini", GEMINI_MODEL) as record:
                    r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=CONFIG)
                    u = r.usage_metadata
                    record(u.prompt_token_count, u.candidates_token_count)
                contents.append(r.candidates[0].content)
                if not r.function_calls:
                    root.set_attribute("app.steps", step)
                    return r.text
                parts = [types.Part.from_function_response(name=c.name, response=run_tool(c))   # STEP 3: tool spans
                         for c in r.function_calls]
                contents.append(types.Content(role="user", parts=parts))
        return "Stopped: too many steps."


print("A:", run("What is (31 - 24) * 1.8, and what is the weather in Hyderabad right now?"))
print_trace("TRACE of one agent run")
