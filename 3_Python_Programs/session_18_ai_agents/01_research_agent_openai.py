"""
Session 18 - Part 5 - A research agent (OpenAI).

Tools:
  web_search  - built into OpenAI (server-side): the provider runs the search for us
  save_note   - our function: store findings with sources
  write_report- our function: save the final Markdown report
The agent plans, searches, takes notes, checks for gaps, and writes a briefing.

Run: python 01_research_agent_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json, pathlib, re
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
NOTES = []
OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)


def save_note(topic, content, source_url=""):
    NOTES.append({"topic": topic, "content": content, "source": source_url})
    return f"Saved note #{len(NOTES)}."


def write_report(title, markdown):
    # keep only letters and digits in the file name: the model's title may contain ":" or "/",
    # which are not allowed in Windows file names
    safe_name = re.sub(r"[^a-z0-9]+", "_", title.lower())[:40].strip("_") or "report"
    path = OUT / (safe_name + ".md")
    path.write_text(markdown, encoding="utf-8")
    return f"Report written to {path}"


IMPL = {"save_note": save_note, "write_report": write_report}
TOOLS = [
    {"type": "web_search"},                                             # server-side tool
    {"type": "function", "name": "save_note", "description": "Save a key finding with its source URL.",
     "parameters": {"type": "object", "properties": {"topic": {"type": "string"}, "content": {"type": "string"},
                    "source_url": {"type": "string"}}, "required": ["topic", "content"]}},
    {"type": "function", "name": "write_report", "description": "Write the final Markdown report. Call once at the end.",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "markdown": {"type": "string"}},
                    "required": ["title", "markdown"]}},
]
SYSTEM = """You are a meticulous research agent.
1. Write a short research plan (3-5 sub-questions).
2. Search for each sub-question. Save key findings as notes with sources.
3. If something important is missing or sources conflict, search again.
4. Write a one-page briefing (summary, key findings, open questions, sources) with write_report.
Prefer recent, authoritative sources. Never invent facts or URLs."""


def run_agent(goal, max_steps=20):
    items = [{"role": "user", "content": goal}]
    for step in range(max_steps):                                       # guardrail: step limit
        r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=items, tools=TOOLS)
        items += r.output
        for o in r.output:
            if o.type == "web_search_call":
                print(f"[step {step}] web search")
        calls = [o for o in r.output if o.type == "function_call"]
        if not calls:
            return r.output_text
        for c in calls:
            args = json.loads(c.arguments)
            print(f"[step {step}] {c.name}({str(args)[:80]})")
            try:
                output = IMPL[c.name](**args)
            except Exception as e:                                      # return errors so the model can recover
                output = f"Error: {type(e).__name__}: {e}"
            items.append({"type": "function_call_output", "call_id": c.call_id, "output": output})
    return "Step limit reached."


print(run_agent("Research the current state of small language models (under 10B parameters): "
                "leading models, use cases and trade-offs. Write a one-page briefing."))
