"""
Session 18 - Part 5 - A research agent (Gemini).

Tools:
  web_search   - Gemini's Google Search grounding, wrapped as OUR tool: the agent asks for a search,
                 we run a grounded Gemini call, and return the findings + source URLs
  save_note    - our function: store findings with sources
  write_report - our function: save the final Markdown report to outputs/
The agent plans, searches, takes notes, checks for gaps, and writes a briefing.

Guardrails: a step limit, "never invent URLs", and tool errors returned to the model instead of crashing.
Gemini free tier: one run can use 10-20 requests (about a whole day's free limit for one model).

Run:      python 01_research_agent_gemini.py
Expected: [step N] lines as the agent works, then a summary; the report is saved in outputs/.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import re
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()
NOTES = []
OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)


# ---------- STEP 1: the tools (normal Python functions) ----------
def web_search(query):
    """A Google-Search-grounded call; returns findings and the source URLs it used."""
    r = client.models.generate_content(model=GEMINI_MODEL, contents=f"Search the web and summarise findings for: {query}",
                                       config=gemini_config(tools=[types.Tool(google_search=types.GoogleSearch())]))
    meta = r.candidates[0].grounding_metadata
    sources = [c.web.uri for c in (meta.grounding_chunks or [])][:5] if meta else []
    return {"findings": r.text, "sources": sources}


def save_note(topic, content, source_url=""):
    NOTES.append({"topic": topic, "content": content, "source": source_url})
    return {"saved": len(NOTES)}


def write_report(title, markdown):
    # keep only letters and digits in the file name: the model's title may contain ":" or "/",
    # which are not allowed in Windows file names
    safe_name = re.sub(r"[^a-z0-9]+", "_", title.lower())[:40].strip("_") or "report"
    path = OUT / (safe_name + ".md")
    path.write_text(markdown, encoding="utf-8")
    return {"path": str(path)}


IMPL = {"web_search": web_search, "save_note": save_note, "write_report": write_report}


def run_tool(name, args):
    """Run one tool; return errors to the model so it can recover (Session 17)."""
    try:
        return IMPL[name](**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---------- STEP 2: what the model sees - tool definitions + instructions ----------
DECLS = [
    types.FunctionDeclaration(name="web_search", description="Search the web. Returns findings and source URLs.",
                              parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}),
    types.FunctionDeclaration(name="save_note", description="Save a key finding with its source URL.",
                              parameters={"type": "object", "properties": {"topic": {"type": "string"}, "content": {"type": "string"},
                                          "source_url": {"type": "string"}}, "required": ["topic", "content"]}),
    types.FunctionDeclaration(name="write_report", description="Write the final Markdown report. Call once at the end.",
                              parameters={"type": "object", "properties": {"title": {"type": "string"}, "markdown": {"type": "string"}},
                                          "required": ["title", "markdown"]}),
]
SYSTEM = """You are a meticulous research agent.
1. Write a short research plan (3-5 sub-questions).
2. Search for each sub-question. Save key findings as notes with sources.
3. If something important is missing or sources conflict, search again.
4. Write a one-page briefing (summary, key findings, open questions, sources) with write_report.
Never invent facts or URLs."""
CONFIG = gemini_config(system_instruction=SYSTEM, tools=[types.Tool(function_declarations=DECLS)],
                       automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))


# ---------- STEP 3: the agent loop ----------
def run_agent(goal, max_steps=20):
    contents = [types.Content(role="user", parts=[types.Part(text=goal)])]
    for step in range(max_steps):                                       # guardrail: step limit
        r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=CONFIG)
        contents.append(r.candidates[0].content)
        if not r.function_calls:                                        # no tool requested -> done
            return r.text
        parts = []
        for c in r.function_calls:
            print(f"[step {step}] {c.name}({str(dict(c.args or {}))[:80]})")
            parts.append(types.Part.from_function_response(name=c.name, response={"result": run_tool(c.name, dict(c.args or {}))}))
        contents.append(types.Content(role="user", parts=parts))         # all results in one message
    return "Step limit reached."


print(run_agent("Research the current state of small language models (under 10B parameters): "
                "leading models, use cases and trade-offs. Write a one-page briefing."))
