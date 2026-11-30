"""
Shared helper for the mini projects: the same few LLM operations for BOTH providers.

Each app picks "Gemini" or "OpenAI" in its sidebar and calls these functions, so the app code stays about
the app, not about two SDKs. Everything here is what you learned in the sessions, wrapped in small functions:

    ask(provider, prompt, system)                     one question, one answer            (Session 1, 9)
    stream_chat(provider, system, history)            a chat reply, piece by piece        (Sessions 1, 11)
    ask_json(provider, prompt, Schema, image=...)     a validated Pydantic object; images  (Sessions 10, 25)
    run_agent(provider, system, question, tools, impl)  the tool-use loop                 (Sessions 17, 18)
    friendly_error(e)                                 a plain-English explanation of an API error

Model names and keys come from 3_Python_Programs/.env, like every other program in the course.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import base64
import json

from common.config import (GEMINI_MODEL, OPENAI_MODEL, _explain, gemini_client, gemini_config,
                           openai_client)

PROVIDERS = ["Gemini", "OpenAI"]


def model_name(provider):
    return OPENAI_MODEL if provider == "OpenAI" else GEMINI_MODEL


def _gemini_contents(history):
    """Gemini uses role "model" (not "assistant") and a list of parts."""
    from google.genai import types
    return [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
            for m in history]


# ------------------------------------------------------------------ plain text
def ask(provider, prompt, system=None, max_tokens=1500):
    if provider == "OpenAI":
        r = openai_client().responses.create(model=OPENAI_MODEL, instructions=system, input=prompt,
                                             max_output_tokens=max_tokens)
        return r.output_text or ""
    r = gemini_client().models.generate_content(model=GEMINI_MODEL, contents=prompt,
                                                config=gemini_config(system_instruction=system, max_output_tokens=max_tokens))
    return r.text or ""


def stream_chat(provider, system, history, temperature=0.7):
    """Yield the reply in small pieces. history = [{"role": "user"|"assistant", "content": "..."}]"""
    if provider == "OpenAI":
        with openai_client().responses.stream(model=OPENAI_MODEL, instructions=system, input=history,
                                              temperature=temperature) as stream:
            for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
        return
    for chunk in gemini_client().models.generate_content_stream(
            model=GEMINI_MODEL, contents=_gemini_contents(history),
            config=gemini_config(system_instruction=system, temperature=temperature)):
        yield chunk.text or ""


# ------------------------------------------------------------------ structured output (+ optional image)
def ask_json(provider, prompt, schema, image_bytes=None, mime_type="image/png", system=None):
    """Return a validated `schema` (Pydantic) object. Pass image_bytes to let the model read a picture."""
    if provider == "OpenAI":
        content = [{"type": "input_text", "text": prompt}]
        if image_bytes:
            b64 = base64.standard_b64encode(image_bytes).decode()
            content.insert(0, {"type": "input_image", "image_url": f"data:{mime_type};base64,{b64}"})
        r = openai_client().responses.parse(model=OPENAI_MODEL, instructions=system, text_format=schema,
                                            input=[{"role": "user", "content": content}])
        return r.output_parsed
    from google.genai import types
    contents = [prompt]
    if image_bytes:
        contents.insert(0, types.Part.from_bytes(data=image_bytes, mime_type=mime_type))   # images BEFORE the question
    r = gemini_client().models.generate_content(
        model=GEMINI_MODEL, contents=contents,
        config=gemini_config(system_instruction=system, response_mime_type="application/json", response_schema=schema))
    if r.parsed is None:
        raise ValueError("The model did not return valid data. Please try again.")
    return r.parsed


# ------------------------------------------------------------------ the agent loop (tool use)
def run_agent(provider, system, question, tools, impl, max_steps=8):
    """The Session 17 tool loop for either provider.
    tools = [{"name", "description", "parameters"}], impl = {"name": python_function}
    Returns (final_answer, steps) where steps = [(tool_name, args, result), ...] so the app can show its work."""
    steps = []

    def call_tool(name, args):
        try:
            result = impl[name](**args)
        except Exception as e:                                  # errors go back to the model (Session 17)
            result = {"error": str(e)}
        steps.append((name, args, result))
        return result

    if provider == "OpenAI":
        client = openai_client()
        items = [{"role": "user", "content": question}]
        openai_tools = [{"type": "function", **t} for t in tools]
        for _ in range(max_steps):
            r = client.responses.create(model=OPENAI_MODEL, instructions=system, input=items, tools=openai_tools)
            calls = [o for o in r.output if o.type == "function_call"]
            if not calls:
                return r.output_text or "", steps
            items += r.output
            for c in calls:
                result = call_tool(c.name, json.loads(c.arguments or "{}"))
                items.append({"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(result, default=str)})
        return "Stopped: too many steps.", steps

    from google.genai import types
    client = gemini_client()
    config = gemini_config(system_instruction=system,
                           tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**t) for t in tools])],
                           automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    for _ in range(max_steps):
        r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        contents.append(r.candidates[0].content)
        if not r.function_calls:
            return r.text or "", steps
        parts = [types.Part.from_function_response(name=c.name, response={"result": call_tool(c.name, dict(c.args or {}))})
                 for c in r.function_calls]
        contents.append(types.Content(role="user", parts=parts))
    return "Stopped: too many steps.", steps


# ------------------------------------------------------------------ errors in plain English
def friendly_error(e):
    """Turn an API error into a short message for the web page (same explanations as the course programs)."""
    explained = _explain(e)
    if explained:
        title, _, fix = explained
        return f"**{title}**\n\n{fix}"
    if isinstance(e, SystemExit):                               # a missing API key (from common/config.py)
        return f"**Setup needed:** {e}"
    return f"**Something went wrong:** {type(e).__name__}: {e}"
