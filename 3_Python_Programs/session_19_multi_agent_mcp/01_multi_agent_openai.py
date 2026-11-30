"""
Session 19 - Part 3 - Orchestrator + parallel workers (OpenAI, async).

1. Orchestrator plans 3-4 independent subtasks (structured output)
2. Workers research them IN PARALLEL, each with a fresh context + web search
3. Orchestrator synthesises the final report

Run:      python 01_multi_agent_openai.py
Expected: PLAN: [...sub-questions...], then a report with sections and sources.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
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
