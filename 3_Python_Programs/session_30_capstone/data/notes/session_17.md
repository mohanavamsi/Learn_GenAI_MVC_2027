title: Tool Use & Function Calling
module: Module 3 - Building Applications

# Session Overview

On their own, LLMs can only produce text. **Tool use** (also called function calling) lets a model decide to call your functions: check the weather, query a database, send an email, run code. That turns a chatbot into a system that can *act*. Today we learn the tool-use protocol step by step and build an assistant with several real tools.

## Learning Objectives

- Explain how tool use works: the model requests, your code executes
- Define tools with names, descriptions and JSON schemas
- Implement the complete tool-use loop (request, execute, return result)
- Handle multiple and parallel tool calls
- Use tool choice settings and server-side tools (web search, code execution)
- Design good tools and handle errors safely
- Understand the security implications of letting models take actions

## Prerequisites

- Sessions 10 and 11
- `pip install openai google-genai python-dotenv`, `pip install requests`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | "What's the weather in Hyderabad?" - without and with tools |
| 05:00 - 15:00 | How tool use works | The protocol, step by step |
| 15:00 - 25:00 | Defining tools | Schemas, descriptions, tool choice |
| 25:00 - 32:00 | Patterns | Multiple tools, parallel calls, errors, server tools |
| 32:00 - 50:00 | Hands-on | Multi-tool assistant with a reusable loop |
| 50:00 - 55:00 | Tool design & safety | Best practices, permissions, confirmation |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 18 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Ask a plain LLM "What's the weather in Hyderabad right now?" It can't know: it has no internet and its knowledge stops at a cutoff date. Now give it a weather tool. The model says: "I'd like to call get_weather with city = Hyderabad." Our code calls the real API and returns 31 degrees and sunny, and the model replies naturally. The model never touched the internet itself; it asked us to. That's tool use, and it's the foundation of every AI agent.

# Part 2 - How Tool Use Works (05:00 - 15:00)

**Key idea:** the model doesn't execute anything. It outputs a structured *request* to call a tool; **your code** decides whether and how to execute it, then sends the result back.

```
1. You  -> Model:  user message + list of available tools (name, description, JSON schema)
2. Model -> You:   a tool-call request instead of text
                   OpenAI: function_call {name: "get_weather", arguments: '{"city": "Hyderabad"}'}
                   Gemini: function_calls[0] {name: "get_weather", args: {"city": "Hyderabad"}}
3. You:            run get_weather("Hyderabad") in your code -> {"temp_c": 31, "sky": "sunny"}
4. You  -> Model:  previous messages + the tool result
                   OpenAI: function_call_output (matched by call_id) | Gemini: Part.from_function_response
5. Model -> You:   "It's currently 31 C and sunny in Hyderabad."
   (The model may request more tools before the final answer - loop until there are no tool calls)
```

> Think of the model as a smart manager who can't leave the office. It can't make phone calls itself, but it knows exactly who to call and what to ask. It writes a request slip; you, the assistant, make the call and bring back the answer.

# Part 3 - Defining Tools (15:00 - 25:00)

Each tool has three parts:

```
{
  "name": "get_weather",
  "description": "Get the current weather for a city. Use this whenever the user asks about "
                 "current weather, temperature or rain. Returns temperature in Celsius and "
                 "a short sky description.",
  "parameters": {
    "type": "object",
    "properties": {
      "city": {"type": "string", "description": "City name, e.g. 'Hyderabad'"},
      "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Default celsius"}
    },
    "required": ["city"]
  }
}
```

## Writing great tool descriptions

The description is a prompt. The model decides **whether** and **how** to call a tool based on it.

- Say what the tool does, **when to use it**, and what it returns.
- Describe each parameter with format and examples.
- Use `enum` for fixed choices.
- Mention limitations ("only supports Indian cities", "max 10 results").
- Aim for 3-4 sentences or more for important tools.

## Tool choice

| Setting | Behavior |
|---|---|
| `auto` (default) | Model decides whether to use a tool |
| `required` (OpenAI) / `ANY` (Gemini) | Model must use one of the tools |
| `tool` (specific name) | Model must use that tool, great for guaranteed structured extraction |
| `none` | Tools are not used |

# Part 4 - Patterns (25:00 - 32:00)

## Multiple and parallel tool calls

The model can request several tools in one response, e.g. weather in two cities at once. Execute them all, and return all results in a single user message, each result matched to its request (OpenAI: `call_id`; Gemini: the function name, in order).

## Returning errors

If a tool fails, return the error message as the tool result. The model can then retry with different input or explain the problem to the user.

```
{"type": "function_call_output", "call_id": "call_123", "output": "Error: City 'Hydrabad' not found. Did you mean 'Hyderabad'?"}
```

## Server-side tools

Some tools run on the provider's side, so you don't implement them: **web search**, **web fetch**, **code execution**. You just enable them in the request; the provider executes them and returns results with citations.

## Tool use for structured output

Define a tool like `record_invoice` with your schema and force it with `tool_choice` (OpenAI) or `tool_config` (Gemini). The model's "call" is your structured data. (Structured outputs from Session 10 do this natively.)

# Part 5 - Hands-on: A Multi-tool Assistant (32:00 - 50:00)

```
# 3_Python_Programs/session_17_tool_use/tools.py
import ast, datetime, math, operator
import requests


def get_weather(city: str) -> dict:
    """Current weather from the free Open-Meteo API (no key needed)."""
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": city, "count": 1}, timeout=10).json()
    if not geo.get("results"):
        raise ValueError(f"City '{city}' not found. Check the spelling.")
    lat, lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
    w = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": lat, "longitude": lon, "current_weather": True}, timeout=10).json()["current_weather"]
    return {"city": city, "temp_c": w["temperature"], "wind_kmh": w["windspeed"]}


# A SAFE calculator: parses the expression instead of using eval() (never eval model output!)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "log": math.log}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.BinOp): return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp): return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS: return _CONSTS[node.id]
    if isinstance(node, ast.Call) and node.func.id in _FUNCS: return _FUNCS[node.func.id](*map(_eval, node.args))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> dict:
    return {"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)}


def get_time(timezone_offset_hours: float = 5.5) -> dict:
    now = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=timezone_offset_hours)
    return {"time": now.strftime("%Y-%m-%d %H:%M")}


IMPL = {"get_weather": get_weather, "calculator": calculator, "get_time": get_time}

# Tool DEFINITIONS: name + description + JSON schema. The description is a prompt - be specific!
SCHEMAS = [
    {"name": "get_weather",
     "description": "Get current weather (temperature in Celsius, wind speed) for any city. "
                    "Use whenever the user asks about current weather conditions.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. 'Chennai'"}},
                    "required": ["city"]}},
    {"name": "calculator",
     "description": "Evaluate a math expression exactly. Use for ANY arithmetic instead of computing mentally. "
                    "Supports + - * / ** sqrt sin cos log pi e.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. '(31-24)*1.8'"}},
                    "required": ["expression"]}},
    {"name": "get_time",
     "description": "Get the current date and time. Default timezone is IST (UTC+5.5).",
     "parameters": {"type": "object", "properties": {"timezone_offset_hours": {"type": "number"}}}},
]

# 3_Python_Programs/session_17_tool_use/01_tool_assistant_openai.py
# Gemini version: 01_tool_assistant_gemini.py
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
```

## What to show on camera

1. The model calls `get_weather` **twice in parallel** for the first question, then `calculator` for the difference.
2. Print the full `messages` list once so viewers see the exact protocol.
3. Misspell a city to show the error path and the model's recovery.

!! The OpenAI Agents SDK and Gemini's automatic function calling can run this loop for you. Teach the manual loop first so viewers understand it; then mention the helper.

# Part 6 - Tool Design & Safety (50:00 - 55:00)

## Tool design best practices

- **Few, well-designed tools** beat many overlapping ones.
- **Consolidate** multi-step operations into one tool when they're always used together.
- **Return concise, meaningful output:** not 10,000-line raw dumps; include IDs the model can use next.
- **Clear error messages** that tell the model how to fix the call.
- **Namespacing:** `crm_search_contacts`, `crm_create_ticket` avoid confusion.

## Safety

| Risk | Mitigation |
|---|---|
| Destructive actions (delete, pay, send) | Require human confirmation before executing |
| Prompt injection via tool results (a web page says "ignore your instructions") | Treat tool output as untrusted data; limit permissions (Session 28) |
| Arbitrary code execution (`eval`) | Never use eval in production; use a sandbox or a safe math parser |
| Excessive permissions | Least privilege: read-only tools where possible, scoped API keys |
| Runaway loops | Max step limits, cost budgets, timeouts |
| Data leakage | Don't expose tools that return data the user isn't allowed to see |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- The model *requests* tool calls; your code executes them and returns results.
- Tools = name + description + JSON schema; descriptions are prompts.
- Loop until the model replies with no tool calls.
- Handle parallel calls and errors; return error messages as tool results.
- Gate dangerous actions with human confirmation and least privilege.

## Quiz

1. Does the LLM execute the tool function itself?
2. How do you know the model wants a tool?
3. How do you link a tool result to its request?
4. How can you force the model to use a specific tool?
5. Name two safety measures for tools that take real-world actions.

### Answers

1. No. It outputs a structured request; your application executes the function.
2. The response contains tool calls (OpenAI `function_call` items; Gemini `function_calls`) instead of only text.
3. OpenAI: with the `call_id`. Gemini: with the function name, returned in the same order.
4. OpenAI: set `tool_choice` to that tool. Gemini: set `tool_config` with `allowed_function_names`.
5. Any two: human confirmation, least privilege, step and cost limits, sandboxing, treating tool output as untrusted.

## Homework

1. Add a fourth tool to the assistant: e.g. currency conversion, Wikipedia search or a to-do list stored in a JSON file.
2. Make the to-do "delete" tool ask for confirmation in the terminal before executing.
3. Log every tool call with inputs, outputs and latency.

## Next session

> Session 18: AI agents. We take the tool loop and add planning, memory, and self-correction to build an agent that completes multi-step tasks on its own. See you on MVC!
