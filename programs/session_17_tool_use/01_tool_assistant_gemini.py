"""
Session 17 - Part 5 - A multi-tool assistant with a manual tool-use loop (Gemini).

Gemini returns function_calls; we run them and reply with Part.from_function_response.
(The Gemini SDK can also run Python functions automatically - we do it by hand to SEE the protocol.)

Run:      python 01_tool_assistant_gemini.py      (about 8 requests)
Watch:    "-> calling ..." lines: parallel weather calls for two cities, then the calculator,
          and recovery from the misspelled city "Hydrabad".
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL
from tools import IMPL, SCHEMAS

client = gemini_client()
CONFIG = gemini_config(
    tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**s) for s in SCHEMAS])],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),   # we run the loop ourselves
)


def run(user_message, max_steps=8):
    """The tool-use loop: ask -> run the requested tools -> send results back -> repeat."""
    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]
    for _ in range(max_steps):
        r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=CONFIG)
        if not r.function_calls:                                 # no tool requested -> final answer
            return r.text
        contents.append(r.candidates[0].content)                 # keep the model's requests in history
        parts = []
        for call in r.function_calls:
            print(f"  -> calling {call.name}({dict(call.args)})")
            try:
                result = IMPL[call.name](**call.args)
            except Exception as e:
                result = {"error": str(e)}
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=parts))  # all results in one message
    return "Stopped: too many steps."


for q in ["What's the weather in Hyderabad and Delhi? Which is warmer and by how much?",
          "What time is it now in India?",
          "What is the weather in Hydrabad?"]:
    print("\nQ:", q)
    print("A:", run(q))
