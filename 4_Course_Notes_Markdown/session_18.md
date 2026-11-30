title: AI Agents - The Agent Loop, Planning & Memory
module: Module 3 - Building Applications

# Session Overview

An **AI agent** is an LLM that works toward a goal by repeatedly deciding what to do, using tools, observing the results and adjusting, until the task is done. Agents can research topics, fix bugs across a codebase, or process a stack of documents with little supervision. Today we define agents precisely, study workflow patterns versus autonomous agents, add planning and memory, and build a research agent from scratch.

## Learning Objectives

- Define an agent and distinguish it from workflows and chatbots
- Understand the agent loop: think, act, observe
- Know common workflow patterns: chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer
- Add planning, reflection and memory to agents
- Build a research agent with web search and note-taking tools
- Apply guardrails: step limits, budgets, human checkpoints
- Know when NOT to build an agent

## Prerequisites

- Session 17
- `pip install openai google-genai python-dotenv`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | An agent researches a topic and writes a report on its own |
| 05:00 - 15:00 | What is an agent? | Definitions, the loop, ReAct |
| 15:00 - 25:00 | Workflows vs agents | Five workflow patterns; when to use autonomy |
| 25:00 - 33:00 | Planning, reflection & memory | Making agents more capable |
| 33:00 - 50:00 | Hands-on | Research agent with search, notes and a final report |
| 50:00 - 55:00 | Reliability & safety | Failure modes and guardrails |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 19 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! I gave an agent one sentence: "Research the current state of small language models and write me a one-page briefing." Then I let go. It searched the web, read pages, took notes, noticed a gap, searched again, and wrote a structured report with sources. I didn't tell it HOW, only WHAT. Today we build that agent and learn the principles behind it.

# Part 2 - What is an Agent? (05:00 - 15:00)

## Definition

An **agent** is a system where an LLM **dynamically directs its own process and tool usage**, deciding the next step based on what it observes, in a loop, until it reaches a goal or a stopping condition.

| | Chatbot | Workflow | Agent |
|---|---|---|---|
| Who decides the steps? | User drives each turn | Developer hard-codes the steps | The model decides |
| Tools | Maybe | Fixed sequence | Chosen dynamically |
| Number of LLM calls | One per turn | Fixed | Variable, open-ended |
| Predictability | High | High | Lower |
| Best for | Q&A, conversation | Well-defined repeatable tasks | Open-ended, multi-step tasks |

## The agent loop

```
              +---------------------------------------+
              v                                       |
Goal --> [THINK: what should I do next?] --> [ACT: call a tool] --> [OBSERVE: result]
              |
              +--> [DONE: final answer]  (when the goal is met or limits reached)
```

This is the same tool loop from Session 17. What makes it an agent is the **open-ended goal** and the model choosing its own path across many steps.

## ReAct (Reason + Act)

The ReAct pattern (2022) interleaves reasoning and action: Thought, Action, Observation, Thought, Action... Modern models with extended thinking and native tool use do this inherently; they think between tool calls.

> An agent is like a junior employee given a goal instead of a checklist. "Find three venues for our team offsite under Rs 2 lakh." They plan, search, call venues, compare, and come back with a recommendation. Your job as the builder: give them good tools, clear goals, and sensible limits.

# Part 3 - Workflows vs Agents (15:00 - 25:00)

Anthropic's "Building Effective Agents" guide recommends: **start simple**. Many problems are solved by a workflow, with predictable steps you define, rather than a fully autonomous agent.

| Pattern | How it works | Example |
|---|---|---|
| Prompt chaining | Fixed sequence of LLM calls | Draft, then translate, then format |
| Routing | Classify input, send to a specialized prompt/model | Support ticket to billing / tech / sales handler |
| Parallelization | Run subtasks simultaneously (sectioning) or the same task several times (voting) | Review code for security, style and bugs in parallel |
| Orchestrator-workers | A lead LLM breaks the task down and delegates to worker LLMs | Multi-file code change; research across subtopics |
| Evaluator-optimizer | One LLM generates, another critiques, loop until good | Translation refinement, essay polishing |
| Autonomous agent | LLM loops with tools until the goal is met | Coding agents, deep research |

## When to use an agent

- The task is **open-ended**; you can't predict the steps.
- The task has **many steps** with decisions based on intermediate results.
- There's a way to **verify progress** (tests pass, information found).
- The value of the task justifies higher **cost and latency**.
- Errors are **recoverable** or there's human review.

# Part 4 - Planning, Reflection & Memory (25:00 - 33:00)

## Planning

- **Plan first:** ask the agent to write a step-by-step plan before acting, and update it as it learns.
- **Todo lists:** give the agent a tool to manage a checklist; it keeps long tasks on track.
- **Decomposition:** break big goals into sub-goals, possibly delegated to sub-agents (Session 19).

## Reflection

After a step or at the end, the agent checks its own work: "Did this answer the question? What's missing?" Even better: verify with **objective checks**, such as running tests, validating JSON, or checking a calculation with a tool.

## Memory

| Type | What it is | Implementation |
|---|---|---|
| Short-term / working memory | The current context window: messages, tool results | Conversation history; compaction when long |
| Scratchpad / notes | Things the agent writes down for itself during a task | A `save_note` tool; a progress file |
| Long-term memory | Facts that persist across sessions (user preferences, past results) | Files, a database, or a vector store with retrieval |
| Procedural memory | Learned instructions / skills | System prompts, skill files loaded on demand |

> Context is the agent's most precious resource. Good agent design is largely "context engineering": giving the model exactly the right information at each step, no more and no less.

# Part 5 - Hands-on: A Research Agent (33:00 - 50:00)

We'll use the provider's **server-side web search tool** plus our own note-taking and report tools.

```
# 3_Python_Programs/session_18_ai_agents/01_research_agent_openai.py
# Gemini version: 01_research_agent_gemini.py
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
```

!! OpenAI provides a built-in `web_search` tool; Gemini uses Google Search grounding, which the program wraps as its own tool. Check each provider's docs for availability and pricing. Alternative: implement your own search tool with a search API (Tavily, Brave, SerpAPI).

## What to show on camera

1. The plan the agent writes first.
2. Searches adapting to results (a follow-up search on a gap).
3. Notes accumulating, then the final report file.
4. Count total tokens and cost: agents are powerful but not cheap.

# Part 6 - Reliability & Safety (50:00 - 55:00)

| Failure mode | Guardrail |
|---|---|
| Infinite loops / repeated actions | Max steps, detect repeated identical tool calls |
| Cost blowup | Token and cost budgets per task |
| Going off-task | Clear goal and success criteria in the system prompt; periodic re-reading of the plan |
| Compounding errors | Verification steps; tests; checkpoints |
| Dangerous actions | Human approval for irreversible actions; sandboxed environments; least privilege |
| Hallucinated results | Require sources; verify with tools |
| Context overflow on long tasks | Compaction, notes files, sub-agents with fresh context |

## Evaluating agents

Measure **task success rate**, steps and tokens per task, cost, time, and human intervention rate, on a fixed set of representative tasks. Read transcripts: agent bugs are usually visible in the trajectory.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- An agent is an LLM in a loop that chooses its own actions toward a goal.
- Start with the simplest pattern; workflows often beat full agents.
- Planning, reflection and memory improve long tasks.
- Context engineering is central to agent quality.
- Always add limits, verification, and human checkpoints for risky actions.

## Quiz

1. What distinguishes an agent from a workflow?
2. What does ReAct stand for and describe?
3. Name three workflow patterns.
4. Give two reasons NOT to use an agent.
5. Name three guardrails for agents.

### Answers

1. In an agent, the model decides the steps and tool usage dynamically; in a workflow, the developer predefines them.
2. Reason + Act: interleaving reasoning steps with tool actions and observations.
3. Any three: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer.
4. The task is simple or predictable; latency/cost matter a lot; errors are costly and hard to detect.
5. Any three: step limits, cost budgets, human approval, sandboxing, verification, least privilege.

## Homework

1. Run the research agent on a topic you care about and read the full transcript.
2. Add a `todo` tool and have the agent maintain a checklist.
3. Add a cost budget that stops the agent when it exceeds a token limit.

## Next session

> Session 19: Multi-agent systems and MCP, the Model Context Protocol. How agents delegate to sub-agents, and how MCP gives any AI app a universal plug for tools and data. See you on MVC!
