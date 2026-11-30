"""
Session 17 - Part 5 - A multi-tool assistant with the tool-use loop (OpenAI Responses API).

The loop:
  1. send messages + tool definitions
  2. if the model returns function_call items -> run them, send function_call_output back
  3. repeat until the model answers with plain text

Run:      python 01_tool_assistant_openai.py
Watch:    "-> calling ..." lines: parallel weather calls for two cities, then the calculator,
          and recovery from the misspelled city "Hydrabad".
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json
from common.config import openai_client, OPENAI_MODEL
from tools import IMPL, SCHEMAS

client = openai_client()
TOOLS = [{"type": "function", **s} for s in SCHEMAS]          # OpenAI tool format


def run(user_message, max_steps=8):
    items = [{"role": "user", "content": user_message}]        # the running conversation
    for _ in range(max_steps):
        r = client.responses.create(model=OPENAI_MODEL, input=items, tools=TOOLS)
        calls = [o for o in r.output if o.type == "function_call"]
        if not calls:                                          # no tool requested -> final answer
            return r.output_text
        items += r.output                                      # keep the model's tool requests in history
        for call in calls:
            args = json.loads(call.arguments)
            print(f"  -> calling {call.name}({args})")
            try:
                result = json.dumps(IMPL[call.name](**args))
            except Exception as e:                              # report errors so the model can recover
                result = f"Error: {e}"
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": result})
    return "Stopped: too many steps."


for q in ["What's the weather in Hyderabad and Delhi? Which is warmer and by how much?",
          "What time is it now in India?",
          "What is the weather in Hydrabad?"]:          # misspelled on purpose -> error path
    print("\nQ:", q)
    print("A:", run(q))
