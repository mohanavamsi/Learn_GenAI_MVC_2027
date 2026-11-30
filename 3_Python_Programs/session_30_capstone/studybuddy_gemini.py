"""
Session 30 - StudyBuddy AI with Google Gemini.

Same tool loop as studybuddy_openai.py:
  1. send the conversation + tool definitions to the model
  2. if the model asks for tools -> run them safely -> send the results back
  3. repeat until the model replies with plain text

Run:  python studybuddy_gemini.py       (terminal chat; for the web UI: streamlit run ui.py)
Try:  "Explain attention like I'm 12"  ->  "Quiz me on session 13"  ->  "1, 3, 2, 4, 1"
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))

from google.genai import errors, types
from common.config import gemini_client, gemini_config, GEMINI_MODEL
from studybuddy_common import SYSTEM, TOOL_SCHEMAS, Quiz, run_tool, trim_history

client = gemini_client()
MAX_STEPS = 6                                                             # guardrail against endless loops
CONFIG = gemini_config(
    system_instruction=SYSTEM,
    tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**s) for s in TOOL_SCHEMAS])],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),   # we run the loop ourselves
)


def write_quiz(prompt):
    """Ask the model for a quiz in the exact Quiz format (structured output, Session 10)."""
    response = client.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=gemini_config(response_mime_type="application/json", response_schema=Quiz))
    if response.parsed is None:
        raise ValueError("The model did not return a valid quiz.")
    return response.parsed


def ask(prompt):
    """One plain model call with no tools or StudyBuddy persona (used by the evaluation judge)."""
    return client.models.generate_content(model=GEMINI_MODEL, contents=prompt,
                                          config=gemini_config(temperature=0)).text or ""


def to_gemini(history):
    """Gemini uses role "model" (not "assistant") and a list of parts."""
    return [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
            for m in history]


def chat(history):
    """history: list of {"role": "user"|"assistant", "content": str}. Returns StudyBuddy's reply."""
    contents = to_gemini(trim_history(history))
    try:
        for _ in range(MAX_STEPS):
            # STEP 1: ask the model
            response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=CONFIG)
            if not response.candidates or response.candidates[0].content is None:
                return "Sorry, I couldn't answer that (the response was empty or blocked)."
            contents.append(response.candidates[0].content)

            # STEP 3: no tool requested -> this is the final answer
            if not response.function_calls:
                return response.text or "Sorry, I have no answer for that."

            # STEP 2: run each requested tool and send all results back in one message
            parts = [types.Part.from_function_response(name=call.name,
                                                       response={"result": run_tool(call.name, dict(call.args or {}), write_quiz)})
                     for call in response.function_calls]
            contents.append(types.Content(role="user", parts=parts))
        return "Sorry, that took too many steps. Please try a simpler question."
    except errors.APIError as e:                 # rate limit, bad key, server error...
        return f"Sorry, the AI service had a problem (error {e.code}). Please try again."


if __name__ == "__main__":
    print("StudyBuddy (Gemini) - press Enter on an empty line to quit")
    history = []
    while question := input("\nYou: ").strip():
        history.append({"role": "user", "content": question})
        answer = chat(history)
        history.append({"role": "assistant", "content": answer})
        print("\nStudyBuddy:", answer)
