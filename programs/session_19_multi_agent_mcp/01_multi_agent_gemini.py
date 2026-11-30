"""
Session 19 - Part 3 - Orchestrator + parallel workers (Gemini, async).

1. Orchestrator plans 3-4 independent subtasks (structured output)
2. Workers research them IN PARALLEL, each with a fresh context + Google Search grounding
3. Orchestrator synthesises the final report
Each worker only sees its own sub-question, so contexts stay small and focused.

Run:      python 01_multi_agent_gemini.py      (about 6 requests)
Expected: PLAN: [...sub-questions...], then a report with sections and sources.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import asyncio
from google.genai import types
from pydantic import BaseModel
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()


class Subtask(BaseModel):
    title: str
    instructions: str


class Plan(BaseModel):
    subtasks: list[Subtask]


async def worker(s):
    """One worker = one sub-question, a fresh context, and web search."""
    r = await client.aio.models.generate_content(model=GEMINI_MODEL,
        contents=f"Sub-question: {s.title}\nInstructions: {s.instructions}",
        config=gemini_config(tools=[types.Tool(google_search=types.GoogleSearch())],
                             system_instruction="You are a focused research assistant. Investigate ONLY your "
                                                "sub-question. Return concise findings with sources."))
    return r.text


async def orchestrate(question):
    # STEP 1: plan (structured output gives us a list we can loop over)
    plan = (await client.aio.models.generate_content(model=GEMINI_MODEL,
            contents=f"Break this question into 3-4 independent sub-questions:\n{question}",
            config=gemini_config(response_mime_type="application/json", response_schema=Plan))).parsed
    print("PLAN:", [s.title for s in plan.subtasks])
    # STEP 2: all workers run at the same time
    findings = await asyncio.gather(*(worker(s) for s in plan.subtasks))
    bundle = "\n\n".join(f"<findings topic='{s.title}'>\n{f}\n</findings>" for s, f in zip(plan.subtasks, findings))
    # STEP 3: one final call combines everything
    r = await client.aio.models.generate_content(model=GEMINI_MODEL, contents=f"Question: {question}\n\n{bundle}",
        config=gemini_config(system_instruction="Synthesize the findings into a clear report with sections and sources. Note conflicts."))
    return r.text

print(asyncio.run(orchestrate("How are Indian startups using generative AI in 2026?")))
