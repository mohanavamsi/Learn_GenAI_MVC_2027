# Session 17 – Tool Use and Function Calling (Programs)

> **Level:** 🟡 Intermediate · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~10

`tools.py` contains the tool functions and their schemas, shared by both assistants. The weather tool uses the free Open-Meteo API, so it needs no key.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `tools.py` | Tools = name + description + JSON schema; a safe calculator (never `eval` model output) |
| 2 | `01_tool_assistant_openai.py` | Responses API: function_call, then function_call_output, matched by call_id |
| 3 | `01_tool_assistant_gemini.py` | Gemini: function_calls, then Part.from_function_response; manual loop |

Watch for: parallel calls (two cities), the calculator for the difference, and recovery from a misspelled city.

Exercises: a to-do tool with human confirmation before deletes.
