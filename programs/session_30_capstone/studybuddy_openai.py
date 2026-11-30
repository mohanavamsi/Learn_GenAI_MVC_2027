"""
Session 30 - StudyBuddy AI with OpenAI.

How one question is answered (the tool loop from Session 17):
  1. send the conversation + tool definitions to the model
  2. if the model asks for tools -> run them safely -> send the results back
  3. repeat until the model replies with plain text

Run:  python studybuddy_openai.py       (terminal chat; for the web UI: streamlit run ui.py)
Try:  "Explain attention like I'm 12"  ->  "Quiz me on session 13"  ->  "1, 3, 2, 4, 1"
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json

import openai
from common.config import openai_client, OPENAI_MODEL
from studybuddy_common import SYSTEM, TOOL_SCHEMAS, Quiz, run_tool, trim_history

client = openai_client()
TOOLS = [{"type": "function", **schema} for schema in TOOL_SCHEMAS]      # OpenAI tool format
MAX_STEPS = 6                                                             # guardrail against endless loops


def write_quiz(prompt):
    """Ask the model for a quiz in the exact Quiz format (structured output, Session 10)."""
    response = client.responses.parse(model=OPENAI_MODEL, input=prompt, text_format=Quiz)
    if response.output_parsed is None:
        raise ValueError("The model did not return a valid quiz.")
    return response.output_parsed


def ask(prompt):
    """One plain model call with no tools or StudyBuddy persona (used by the evaluation judge)."""
    return client.responses.create(model=OPENAI_MODEL, input=prompt, temperature=0).output_text or ""


def chat(history):
    """history: list of {"role": "user"|"assistant", "content": str}. Returns StudyBuddy's reply."""
    items = trim_history(history)
    try:
        for _ in range(MAX_STEPS):
            # STEP 1: ask the model
            response = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=items, tools=TOOLS)
            tool_calls = [item for item in response.output if item.type == "function_call"]

            # STEP 3: no tool requested -> this is the final answer
            if not tool_calls:
                return response.output_text or "Sorry, I have no answer for that."

            # STEP 2: run each requested tool and send the result back
            items += response.output
            for call in tool_calls:
                result = run_tool(call.name, json.loads(call.arguments or "{}"), write_quiz)
                items.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
        return "Sorry, that took too many steps. Please try a simpler question."
    except openai.APIError as e:                 # network, rate limit, bad key...
        return f"Sorry, the AI service had a problem ({type(e).__name__}). Please try again."


if __name__ == "__main__":
    print("StudyBuddy (OpenAI) - press Enter on an empty line to quit")
    history = []
    while question := input("\nYou: ").strip():
        history.append({"role": "user", "content": question})
        answer = chat(history)
        history.append({"role": "assistant", "content": answer})
        print("\nStudyBuddy:", answer)
