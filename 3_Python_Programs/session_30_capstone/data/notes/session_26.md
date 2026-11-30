title: Code Generation & AI Coding Assistants
module: Module 5 - Beyond Text

# Session Overview

Code is one of the most valuable things generative AI produces. Developers now use AI for autocomplete, writing functions, explaining code, writing tests, and running agents that fix bugs across whole repositories. Today we learn how code models are trained and evaluated, compare kinds of coding assistants, practice effective workflows, and build a mini coding agent that writes code, runs tests, and fixes its own errors.

## Learning Objectives

- Understand how LLMs learn to code and how code generation is evaluated
- Compare autocomplete, chat, IDE agents and terminal agents
- Use effective workflows: context, specs, tests first, incremental changes, review
- Use Claude Code (or similar agentic tools) for real tasks
- Build a mini coding agent with a test-driven loop
- Understand risks: security bugs, licensing, over-reliance, secrets

## Prerequisites

- Sessions 17-18
- Python with `pytest`; optional: Claude Code installed

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | An agent fixes a failing test suite on its own |
| 05:00 - 13:00 | How code models work | Training data, fill-in-the-middle, evaluation |
| 13:00 - 22:00 | The tool landscape | Autocomplete, chat, IDE agents, terminal agents |
| 22:00 - 33:00 | Effective workflows | Context files, plans, tests, review |
| 33:00 - 50:00 | Hands-on | Mini coding agent with a test loop; Claude Code demo |
| 50:00 - 55:00 | Risks & best practices | Security, licensing, skill growth |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Module 6 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! I have a small project with 5 failing tests. I type one sentence into a coding agent: "Make all the tests pass without changing the tests." It reads the code, runs the tests, edits two files, runs the tests again, fixes one more edge case, and done: all green. Three minutes. AI coding has changed how software gets built. Today we learn to use it well, and to build a mini version ourselves.

# Part 2 - How Code Models Work (05:00 - 13:00)

## Training

- **Pretraining** on large amounts of public code plus natural language. Code is highly structured, which also seems to help general reasoning.
- **Fill-in-the-middle (FIM):** the model sees the code before and after the cursor and predicts the middle, which powers autocomplete.
- **Instruction tuning** on coding Q&A, explanations, commit messages.
- **Reinforcement learning with execution feedback:** generate code, run tests, reward passing solutions (Session 22's verifiable rewards). Agentic coding models are trained on multi-step tasks in real repositories.

## Evaluation

| Benchmark | What it tests |
|---|---|
| HumanEval / MBPP | Write a single function that passes unit tests (largely saturated now) |
| pass@k | Probability that at least one of k samples passes the tests |
| LiveCodeBench | Fresh competitive programming problems (reduces contamination) |
| SWE-bench Verified | Resolve real GitHub issues in real repos, verified by tests |
| Terminal-bench | Complete tasks in a terminal environment |

The shift from function-level benchmarks to **repository-level agentic benchmarks** reflects how coding AI is actually used now.

# Part 3 - The Tool Landscape (13:00 - 22:00)

| Category | What it does | Examples |
|---|---|---|
| Inline autocomplete | Suggests the next lines as you type | GitHub Copilot, Cursor Tab, Codeium/Windsurf |
| Chat assistants | Explain, write snippets, debug in a chat | Claude.ai, ChatGPT, IDE chat panels |
| IDE agents | Edit multiple files, run commands inside the editor | Cursor Agent, Copilot agent mode, Windsurf, Cline |
| Terminal / CLI agents | Work in your repository from the terminal: read, edit, run tests, use git | Claude Code, Codex CLI, Gemini CLI, Aider |
| Cloud / background agents | Take an issue, work asynchronously, open a pull request | Claude Code on the web, Copilot coding agent, Devin |
| App builders | Generate full apps from descriptions | Lovable, Bolt, v0, Replit Agent |

## How an agentic coding tool works

It's the agent loop from Session 18 with developer tools:

```
Tools: read_file, search (grep/glob), edit_file, run_command (tests, build, git), web_fetch
Loop:  understand task -> explore codebase -> plan -> edit -> run tests -> read errors -> fix -> repeat
```

Key ingredients: good codebase search, precise editing, the ability to **run code and see results**, and project memory files.

# Part 4 - Effective Workflows (22:00 - 33:00)

## 1. Give context

- **Project memory files** (e.g. `CLAUDE.md` for Claude Code, `AGENTS.md` for others): build commands, test commands, code style, architecture notes, gotchas. The agent reads these every session.
- Point to relevant files, examples of similar code, and the exact error message.

## 2. Explore, plan, then code

For non-trivial changes: ask the agent to read relevant code and propose a plan **before** editing. Review the plan. Then implement. Many tools have a dedicated plan mode.

## 3. Test-driven development with AI

1. Write (or have the AI write) tests describing the desired behavior.
2. Confirm the tests fail.
3. Ask the AI to implement until the tests pass, **without changing the tests**.
4. Tests give the agent an objective goal to iterate against, which is its most powerful feedback.

## 4. Small, reviewable steps

Smaller diffs are easier to review and less likely to contain hidden problems. Commit often so you can roll back.

## 5. Always review

You are responsible for the code. Read the diff, run it, check edge cases, security and performance.

| Good prompt | Weak prompt |
|---|---|
| "Add pagination to `GET /users` in `api/users.py` (limit/offset, default 20, max 100). Follow the pattern in `api/orders.py`. Add tests in `tests/test_users.py` and run them." | "Add pagination" |
| "This test fails with `KeyError: 'email'` (full trace below). Find the root cause; don't just catch the exception." | "Fix the bug" |

!! Show viewers a real CLAUDE.md from one of your projects. It's the single most practical tip for getting consistent results from coding agents.

# Part 5 - Hands-on (33:00 - 50:00)

## Demo 1: A mini coding agent with a test loop

```
# 3_Python_Programs/session_26_code_generation/coder_tools.py
import pathlib, subprocess, sys

WORK = pathlib.Path(__file__).with_name("workspace")
WORK.mkdir(exist_ok=True)


def safe(path):
    p = (WORK / path).resolve()
    if WORK.resolve() not in p.parents:
        raise ValueError("Path outside workspace is not allowed")
    return p


def write_file(path, content):
    target = safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)     # allow nested paths like tests/test_app.py
    target.write_text(content, encoding="utf-8")
    return f"Wrote {path}"


def read_file(path):
    return safe(path).read_text(encoding="utf-8")


def run_tests():
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short"], cwd=WORK,
                           capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "Tests timed out after 60 seconds (is there an infinite loop?)."
    return (r.stdout + r.stderr)[-3000:]          # last 3000 chars are enough for the model


IMPL = {"write_file": write_file, "read_file": read_file, "run_tests": run_tests}


def run_tool(name, args):
    """Run one tool. Errors (a blocked path, a missing file...) go back to the model as text,
    so the agent can correct itself instead of the whole program crashing (Session 17)."""
    try:
        return IMPL[name](**args)
    except Exception as e:
        return f"Error: {e}"
SCHEMAS = [
    {"name": "write_file", "description": "Create or overwrite a file in the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
    {"name": "read_file", "description": "Read a file from the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "run_tests", "description": "Run pytest in the workspace and return the output.",
     "parameters": {"type": "object", "properties": {}}},
]
SYSTEM = ("You are a careful Python developer. Write the tests first if none exist, then implement, "
          "then run the tests. Iterate until all tests pass. Never weaken or delete tests.")
TASK = ("Create `intervals.py` with `merge_intervals(list[tuple[int,int]]) -> list[tuple[int,int]]` that merges "
        "overlapping intervals. Write thorough pytest tests in `test_intervals.py` (empty input, touching intervals, "
        "unsorted input, nested intervals), then make them pass.")

# 3_Python_Programs/session_26_code_generation/01_mini_coder_openai.py
# Gemini version: 01_mini_coder_gemini.py
import json
from common.config import openai_client, OPENAI_MODEL
from coder_tools import SCHEMAS, SYSTEM, TASK, run_tool

client = openai_client()
TOOLS = [{"type": "function", **s} for s in SCHEMAS]
items = [{"role": "user", "content": TASK}]
for step in range(15):                                     # guardrail: at most 15 steps
    # STEP 1: ask the model what to do next
    r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=items, tools=TOOLS)
    calls = [o for o in r.output if o.type == "function_call"]
    if not calls:                                          # no tool requested -> the agent is finished
        print("\nDONE:", r.output_text); break
    items += r.output

    # STEP 2: run each requested tool and send the result back
    for c in calls:
        args = json.loads(c.arguments)
        out = run_tool(c.name, args)
        print(f"[{step}] {c.name} {args.get('path', '')}" + (f"\n{out[-300:]}" if c.name == "run_tests" else ""))
        items.append({"type": "function_call_output", "call_id": c.call_id, "output": out})
```

On camera: watch the agent write tests, run them (failing), implement, run again, and fix edge cases.

!! Safety lesson built into the demo: the `safe()` path check and test timeout. Real agents need sandboxes. Never let an agent run arbitrary commands on a machine with production credentials.

## Demo 2: Claude Code in a real project

```
npm install -g @anthropic-ai/claude-code    # or the native installer from the docs
cd my-project
claude
> /init                                      # generates a CLAUDE.md for the project
> Explain the architecture of this project.
> Plan: add input validation to the signup endpoint. Don't edit yet.
> Implement the plan and run the tests.
> Review the diff for security issues.
```

Show: codebase exploration, plan mode, permission prompts before commands, running tests, git integration.

# Part 6 - Risks & Best Practices (50:00 - 55:00)

| Risk | Mitigation |
|---|---|
| Subtle bugs that look correct | Tests, code review, run the code |
| Security vulnerabilities (injection, missing auth checks, unsafe deserialization) | Security review prompts, static analysis (SAST), human review |
| Hallucinated packages / APIs | Verify packages exist and are reputable before installing ("slopsquatting" attacks exploit this) |
| Secrets leaking into prompts or code | `.gitignore`, secret scanners; never paste keys into chats |
| License concerns | Use tools with code-reference filters; follow company policy |
| Over-reliance / skill atrophy | Understand every line you merge; use AI to learn, not just to produce |
| Destructive commands | Permission modes, sandboxes, version control, backups |

> My advice for learners: use AI to go faster at things you understand, and to LEARN things you don't, by asking it to explain. Don't ship code you can't explain.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Code models learn from code, FIM, instruction tuning and RL with test execution.
- Benchmarks moved from single functions (HumanEval) to real repositories (SWE-bench).
- Tools range from autocomplete to autonomous terminal and cloud agents.
- Best workflow: context files, explore and plan, tests first, small steps, review.
- Verify security, dependencies and licensing; you own the code.

## Quiz

1. What is fill-in-the-middle training used for?
2. What does pass@k measure?
3. Why are tests so valuable for coding agents?
4. What should go in a project memory file like CLAUDE.md?
5. What is a hallucinated-package attack?

### Answers

1. Autocomplete: predicting code between what's before and after the cursor.
2. The probability that at least one of k generated solutions passes the tests.
3. They give an objective, automatic signal the agent can iterate against.
4. Build/test commands, code style, architecture notes, conventions, gotchas.
5. Attackers publish malicious packages under names that AI models tend to invent, hoping developers install them.

## Homework

1. Run `01_mini_coder_openai.py or 01_mini_coder_gemini.py` with a new task of your own (e.g. a date parser).
2. Use an AI coding tool on a real project with the explore, plan, code, test workflow; note what worked.
3. Write a CLAUDE.md (or AGENTS.md) for one of your projects.

## Next session

> Module 6 begins: production. Session 27: evaluating LLM apps. Metrics, test sets, LLM-as-judge, regression testing, and building an evaluation pipeline, the skill that separates demos from products. See you on MVC!
