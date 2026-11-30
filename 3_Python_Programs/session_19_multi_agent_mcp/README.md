# Session 19 – Multi-Agent Systems and MCP (Programs)

> **Level:** 🔴 Advanced · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~10

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_multi_agent_*.py` | Orchestrator plans, parallel workers with fresh contexts, synthesis. Compare tokens with Session 18. |
| 2 | `notes_server.py` | An MCP server with tools, a resource and a prompt. Test it with `mcp dev notes_server.py`. |
| 3 | `02_mcp_client_openai.py` | The app as MCP host: discover tools, convert them, forward calls |
| 3 | `02_mcp_client_gemini.py` | The Gemini SDK takes an MCP session directly as a tool |
| 4 | `03_a2a_client.py` (+ `a2a_agent_server.py`) | 🆕 A2A: one agent discovers another through its Agent Card and delegates a task. MCP = agent→tools, A2A = agent→agent |

To connect the server to Claude Code: `claude mcp add study-notes -- python <full path>/notes_server.py`.

**`No module named 'mcp.server.fastmcp'`?** You have mcp 2.x, which renamed FastMCP. This session uses mcp 1.x:
`pip install "mcp[cli]>=1.2,<2"` (the course's `requirements.txt` already pins it).
