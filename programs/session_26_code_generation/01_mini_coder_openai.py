"""
Session 26 - Part 5 - A mini coding agent with a test-driven loop (OpenAI).
Watch it: write tests -> run (fail) -> implement -> run -> fix edge cases -> all green.

The agent can only write inside workspace/ (see coder_tools.py), and tests run with a timeout.

Run:      python 01_mini_coder_openai.py      (files appear in workspace/)
Expected: a list of tool calls with pytest output, then DONE and a short summary.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json
from common.config import openai_client, OPENAI_MODEL
from coder_tools import SCHEMAS, SYSTEM, TASK, run_tool

client = openai_client()
TOOLS = [{"type": "function", **s} for s in SCHEMAS]
items = [{"role": "user", "content": TASK}]
for step in range(15):                                     # guardrail: at most 15 steps
    # STEP 1: ask the model what to do next
    r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=items, tools=TOOLS)
    calls = [o for o in r.output if o.type == "function_call"]
    if not calls:                                          # no tool requested -> the agent is finished
        print("\nDONE:", r.output_text); break
    items += r.output

    # STEP 2: run each requested tool and send the result back
    for c in calls:
        args = json.loads(c.arguments)
        out = run_tool(c.name, args)
        print(f"[{step}] {c.name} {args.get('path', '')}" + (f"\n{out[-300:]}" if c.name == "run_tests" else ""))
        items.append({"type": "function_call_output", "call_id": c.call_id, "output": out})
