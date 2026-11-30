# Session 18 – AI Agents (Programs)

> **Level:** 🔴 Advanced · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~30 (the research agent uses 10-20)

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_research_agent_openai.py` | The agent loop with OpenAI's built-in `web_search` plus our note and report tools |
| 1 | `01_research_agent_gemini.py` | Google Search grounding wrapped as our own `web_search` tool |
| 2 | `02_workflow_patterns_gemini.py` | Routing, parallelization, evaluator-optimizer. Start simple! |

Reports are saved to `outputs/`. Notice the guardrails: the step limit, "never invent URLs", and the token cost of agents.

Exercises: `AgentGuard` with a token budget and repeated-call detection.
