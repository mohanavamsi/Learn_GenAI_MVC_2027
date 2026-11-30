"""
Session 19 - Part 5 - An MCP server: "MVC study notes" (works with ANY MCP host).

Exposes:
  tools     add_note, search_notes          (the model decides when to call them)
  resource  notes://session/{session}       (the app loads it into context)
  prompt    quiz_me                         (the user picks it, e.g. as a slash command)

Test:        mcp dev notes_server.py         (browser inspector)
Claude Code: claude mcp add study-notes -- python /full/path/notes_server.py
Clients:     02_mcp_client_openai.py / 02_mcp_client_gemini.py in this folder
"""
import json, pathlib
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("mvc-study-notes")
DB = pathlib.Path(__file__).with_name("notes.json")


def _load():
    return json.loads(DB.read_text(encoding="utf-8")) if DB.exists() else []


def _save(notes):
    DB.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")


@mcp.tool()
def add_note(session: int, title: str, content: str) -> str:
    """Save a study note for a course session (1-30)."""
    notes = _load()
    notes.append({"session": session, "title": title, "content": content})
    _save(notes)
    return f"Saved note '{title}' for session {session}. Total notes: {len(notes)}"


@mcp.tool()
def search_notes(query: str) -> list[dict]:
    """Search study notes by keyword in title or content (case-insensitive)."""
    q = query.lower()
    return [n for n in _load() if q in n["title"].lower() or q in n["content"].lower()]


@mcp.resource("notes://session/{session}")
def notes_for_session(session: int) -> str:
    """All notes for one session, as text."""
    return "\n\n".join(f"## {n['title']}\n{n['content']}" for n in _load() if n["session"] == int(session))


@mcp.prompt()
def quiz_me(session: int) -> str:
    """Create a quiz prompt from a session's notes."""
    return f"Read my notes for session {session} using search tools and quiz me with 5 questions, one at a time."


if __name__ == "__main__":
    mcp.run()          # stdio transport: the host starts this process and talks over stdin/stdout
