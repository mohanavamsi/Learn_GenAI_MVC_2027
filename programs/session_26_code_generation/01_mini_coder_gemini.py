"""
Session 26 - Part 5 - A mini coding agent with a test-driven loop (Gemini).
Watch it: write tests -> run (fail) -> implement -> run -> fix edge cases -> all green.

The agent can only write inside workspace/ (see coder_tools.py), and tests run with a timeout.
Gemini free tier: one run can use 5-15 requests.

Run:      python 01_mini_coder_gemini.py      (files appear in workspace/)
Expected: a list of tool calls with pytest output, then DONE and a short summary.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL
from coder_tools import SCHEMAS, SYSTEM, TASK, run_tool

client = gemini_client()
config = gemini_config(system_instruction=SYSTEM,
                       tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**s) for s in SCHEMAS])],
                       automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
contents = [types.Content(role="user", parts=[types.Part(text=TASK)])]
for step in range(15):                                     # guardrail: at most 15 steps
    # STEP 1: ask the model what to do next
    r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
    contents.append(r.candidates[0].content)
    if not r.function_calls:                               # no tool requested -> the agent is finished
        print("\nDONE:", r.text); break

    # STEP 2: run each requested tool and send all results back in one message
    parts = []
    for c in r.function_calls:
        out = run_tool(c.name, dict(c.args or {}))
        print(f"[{step}] {c.name} {(c.args or {}).get('path', '')}" + (f"\n{out[-300:]}" if c.name == "run_tests" else ""))
        parts.append(types.Part.from_function_response(name=c.name, response={"result": out}))
    contents.append(types.Content(role="user", parts=parts))
