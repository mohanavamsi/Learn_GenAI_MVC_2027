title: Multi-Agent Systems & MCP (Model Context Protocol)
module: Module 3 - Building Applications

# Session Overview

Two big ideas today. First, **multi-agent systems**: splitting work among several agents, such as an orchestrator that delegates to specialist sub-agents. Second, **MCP (Model Context Protocol)**: an open standard, introduced by Anthropic and now widely adopted, that lets any AI application connect to tools and data through a universal interface, like USB-C for AI. We'll build an orchestrator-worker system and our own MCP server.

## Learning Objectives

- Explain when multiple agents beat a single agent, and the costs involved
- Understand multi-agent architectures: orchestrator-workers, pipelines, debate, handoffs
- Build an orchestrator that delegates research to parallel sub-agents
- Explain MCP: hosts, clients, servers; tools, resources, prompts
- Build an MCP server in Python and connect it to Claude Desktop or Claude Code
- Understand MCP security considerations
- Explain A2A, the Agent-to-Agent protocol, and how it complements MCP; delegate a task to another agent

## Prerequisites

- Sessions 17-18
- `pip install openai google-genai python-dotenv`, `pip install "mcp[cli]>=1.2,<2"` (mcp 2.x renamed `FastMCP`, which this session uses; the course `requirements.txt` already pins it)

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | One agent vs a team of agents |
| 05:00 - 12:00 | Multi-agent architectures | Patterns, benefits, costs |
| 12:00 - 22:00 | Hands-on 1 | Orchestrator + parallel sub-agents |
| 22:00 - 30:00 | MCP concepts | The N x M problem, architecture, primitives |
| 30:00 - 42:00 | Hands-on 2 | Build an MCP server; connect it to a host |
| 42:00 - 50:00 | A2A | Agent Cards, tasks; one agent delegates to another (hands-on) |
| 50:00 - 55:00 | Security & ecosystem | Trust, permissions, prompt injection |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Module 4 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! In real companies, big projects aren't done by one person. A manager breaks the work down, specialists work in parallel, and the manager combines the results. AI agents can work the same way. And how do all these agents connect to tools like GitHub, Slack, databases and your files? Through MCP, the Model Context Protocol. Today we build both.

# Part 2 - Multi-Agent Architectures (05:00 - 12:00)

## Why multiple agents?

- **Parallelism:** several sub-agents research different sub-topics at once.
- **Fresh context:** each sub-agent gets a clean context window focused on its subtask, instead of one overloaded context.
- **Specialization:** different system prompts, tools and even models per role.
- **Separation of concerns:** a reviewer agent checks a writer agent's work.

## Patterns

| Pattern | Structure | Example |
|---|---|---|
| Orchestrator-workers | Lead agent plans, spawns workers, synthesizes results | Deep research across 5 subtopics |
| Pipeline / assembly line | Agents in sequence, each transforming the output | Researcher, then writer, then editor |
| Handoffs / routing | A triage agent hands the conversation to a specialist | Support: triage, then billing agent |
| Debate / critique | Agents argue or review each other's work | Proposer vs critic for a decision |
| Hierarchical teams | Managers of managers | Large software projects |

## The costs

Anthropic's write-up of its multi-agent research system reported large quality gains on broad research tasks, but multi-agent runs used **many times more tokens** than single-agent chats. Multi-agent systems are worth it for **high-value, parallelizable** tasks. They are a poor fit for tightly coupled tasks (like most coding) where agents would need to share lots of context.

!! Repeat the Session 18 rule: start simple. Single agent first; go multi-agent only when you see a clear benefit in your evals.

# Part 3 - Hands-on 1: Orchestrator with Parallel Sub-agents (12:00 - 22:00)

```
# 3_Python_Programs/session_19_multi_agent_mcp/01_multi_agent_openai.py
# Gemini version: 01_multi_agent_gemini.py
import asyncio
from pydantic import BaseModel
from common.config import async_openai_client, OPENAI_MODEL

client = async_openai_client()


class Subtask(BaseModel):
    title: str
    instructions: str


class Plan(BaseModel):
    subtasks: list[Subtask]


async def worker(s):
    r = await client.responses.create(model=OPENAI_MODEL, tools=[{"type": "web_search"}],
        instructions="You are a focused research assistant. Investigate ONLY your sub-question. "
                     "Return concise findings with source URLs.",
        input=f"Sub-question: {s.title}\nInstructions: {s.instructions}")
    return r.output_text


async def orchestrate(question):
    plan = (await client.responses.parse(model=OPENAI_MODEL, text_format=Plan,
            input=f"Break this question into 3-4 independent sub-questions:\n{question}")).output_parsed
    print("PLAN:", [s.title for s in plan.subtasks])
    findings = await asyncio.gather(*(worker(s) for s in plan.subtasks))        # parallel workers
    bundle = "\n\n".join(f"<findings topic='{s.title}'>\n{f}\n</findings>" for s, f in zip(plan.subtasks, findings))
    r = await client.responses.create(model=OPENAI_MODEL, input=f"Question: {question}\n\n{bundle}",
        instructions="Synthesize the findings into a clear report with sections and a sources list. Note conflicts.")
    return r.output_text

print(asyncio.run(orchestrate("How are Indian startups using generative AI in 2026?")))
```

Discuss on camera: the parallel workers finish in roughly the time of one, and each has its own clean context. Compare total tokens with the single agent from Session 18.

# Part 4 - MCP Concepts (22:00 - 30:00)

## The N x M problem

Before MCP, every AI app needed a custom integration for every tool: 10 apps x 100 tools = 1,000 integrations. **MCP** standardizes the connection: tool builders write one MCP server, and every MCP-compatible app can use it (N + M instead of N x M).

> MCP is like USB-C for AI. Before USB, every device had its own special cable. Now one standard port connects everything. An MCP server for GitHub works in Claude Desktop, Claude Code, IDEs, and many other AI apps.

## Architecture

```
+-------------------- HOST (e.g. Claude Desktop, Claude Code, an IDE, your app) -----+
|   LLM  <-->  MCP Client 1  <---- stdio ---->  MCP Server: local files            |
|              MCP Client 2  <---- HTTP  ---->  MCP Server: GitHub / Slack / DB     |
+-------------------------------------------------------------------------------------+
```

| Role | Responsibility |
|---|---|
| Host | The AI application the user interacts with; manages clients and permissions |
| Client | One connection to one server, inside the host |
| Server | Exposes capabilities (tools, resources, prompts) over the protocol |

**Transports:** `stdio` for local servers (the host launches a process) and **Streamable HTTP** for remote servers (with OAuth for authentication).

## Server primitives

| Primitive | Controlled by | Purpose | Example |
|---|---|---|---|
| Tools | Model | Functions the model can call | `create_issue`, `query_db` |
| Resources | Application | Data the app can load into context | File contents, DB schemas |
| Prompts | User | Reusable prompt templates, often exposed as slash commands | `/summarize-pr` |

The protocol is JSON-RPC based and includes capability negotiation; newer features include elicitation (servers asking the user for input) and sampling (servers requesting LLM completions through the client).

# Part 5 - Hands-on 2: Build an MCP Server (30:00 - 42:00)

We'll build a "study notes" MCP server using the official Python SDK's FastMCP API.

```
# notes_server.py
import json, pathlib
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("mvc-study-notes")
DB = pathlib.Path(__file__).with_name("notes.json")

def _load():
    return json.loads(DB.read_text()) if DB.exists() else []

def _save(notes):
    DB.write_text(json.dumps(notes, indent=2))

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
    mcp.run()          # stdio transport by default
```

## Test with the MCP Inspector

```
mcp dev notes_server.py        # opens a browser UI to call tools and read resources
```

## Connect to Claude Code

```
claude mcp add study-notes -- python /full/path/to/notes_server.py
```

## Connect to Claude Desktop

Add to the Claude Desktop config file (`claude_desktop_config.json`), then restart the app:

```
{
  "mcpServers": {
    "study-notes": {
      "command": "python",
      "args": ["C:/full/path/to/notes_server.py"]
    }
  }
}
```

Now ask: "Save a note for session 6: self-attention uses queries, keys and values," then "What did I note about attention?"

!! Live demo tip: show the tool-approval prompt the host displays before running a tool. It's a great moment to talk about human-in-the-loop security.

# Part 6 - A2A: Agents Talking to Agents (42:00 - 50:00)

MCP connects an agent to **tools and data**. **A2A (Agent-to-Agent)**, an open protocol started by Google and now
run by the Linux Foundation, connects an agent to **other agents**: maybe built by another team, in another
language, with another LLM. The two fit together: an agent uses MCP for its own tools, and A2A to delegate work.

| | MCP | A2A |
|---|---|---|
| Connects | an agent and its tools / data | an agent and other agents |
| Discovery | the client lists the server's tools | read the other agent's **Agent Card** at `/.well-known/agent-card.json` |
| A request is | a tool call with arguments | a **task**: a message in, status + **artifacts** out |
| The other side is | a function you can see | a black box: you never see its prompts, model or tools |

Every A2A agent publishes an Agent Card (name, description, skills, URL) and accepts JSON-RPC 2.0 requests
(method `message/send`). It answers with a Task that has a status (`working`, `completed`, `failed`,
`input-required`...) and artifacts holding the results. Long tasks can stream updates instead.

```
# 3_Python_Programs/session_19_multi_agent_mcp/03_a2a_client.py  (the key part)
card = requests.get(f"{BASE}/.well-known/agent-card.json").json()        # 1. discover
print(card["name"], [s["id"] for s in card["skills"]])
request = {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {
    "role": "user", "kind": "message", "messageId": str(uuid.uuid4()),
    "parts": [{"kind": "text", "text": "Write a quiz about embeddings"}]}}}
task = requests.post(card["url"], json=request).json()["result"]          # 2. delegate
print(task["status"]["state"], task["artifacts"][0]["parts"][0]["text"])  # 3. read the result
```

`a2a_agent_server.py` is the other side: a small FastAPI "Quiz Writer" agent that publishes its card and
handles the task with Gemini. Running `03_a2a_client.py` starts it, discovers it and delegates a quiz.
The demo writes the protocol by hand so you can see every field; real projects use the official SDK
(`pip install a2a-sdk`).

!! Draw the picture: StudyBuddy (Session 30) could delegate "make a quiz" to a separate Quiz Writer agent over A2A, while it still uses MCP for its notes. Same idea as microservices, for agents.

# Part 7 - Security & Ecosystem (50:00 - 55:00)

| Risk | Mitigation |
|---|---|
| Malicious or compromised servers | Install only servers from trusted sources; review code; pin versions |
| Prompt injection via tool results (e.g. an issue body containing instructions) | Treat tool output as untrusted; approval for sensitive actions |
| Over-broad permissions | Least privilege tokens; read-only servers where possible |
| Tool poisoning (misleading tool descriptions) | Review tool descriptions; use allowlists |
| Data exfiltration combining tools | Be careful combining tools that read private data with tools that send data out |

**Ecosystem:** official and community servers exist for GitHub, Slack, Google Drive, Postgres, filesystems, browsers, and many SaaS products. Directories and registries help discovery.

# Part 8 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Multi-agent systems help with parallel, broad, high-value tasks, at higher token cost.
- Orchestrator-workers: plan, delegate with fresh contexts, synthesize.
- MCP standardizes how AI apps connect to tools and data (N + M instead of N x M).
- MCP servers expose tools (model-controlled), resources (app-controlled), and prompts (user-controlled).
- Trust and permissions matter: MCP servers can take real actions.

## Quiz

1. Name two benefits and one cost of multi-agent systems.
2. What problem does MCP solve?
3. What are the three MCP server primitives?
4. What are the two main MCP transports?
5. Why is combining a "read private email" tool with a "send web request" tool risky?

### Answers

1. Benefits: parallelism, fresh focused contexts, specialization. Cost: many more tokens, plus coordination complexity.
2. The N x M integration problem: one standard protocol connects any AI app to any tool or data source.
3. Tools, resources and prompts.
4. stdio (local) and Streamable HTTP (remote).
5. A prompt injection could make the model read private data and send it to an attacker (data exfiltration).

## Homework

1. Run `01_multi_agent_openai.py or 01_multi_agent_gemini.py` on a research question and compare with the single agent from Session 18.
2. Build the notes MCP server, connect it to Claude Desktop or Claude Code, and add a `delete_note` tool.
3. Install one official MCP server (e.g. filesystem or GitHub) and try three tasks with it.

## Next session

> Module 3 complete: you can build RAG apps, tools, agents and MCP servers! Module 4 is about customizing models. Session 20: Fine-tuning fundamentals: what it is, when it beats prompting and RAG, and how to prepare data. See you on MVC!
