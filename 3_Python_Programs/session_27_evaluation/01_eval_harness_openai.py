"""
Session 27 - Part 5 - An eval harness comparing two prompt versions (OpenAI).

For each test: run the app -> code graders -> LLM judge (rubric, reasoning first) -> metrics table.
Use this before every prompt/model change; fail CI if metrics drop.

Run: python 01_eval_harness_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import statistics, time
from common.config import openai_client, OPENAI_MODEL, OPENAI_SMART_MODEL
from eval_data import TESTS, PROMPTS, JSON_RULE, RUBRIC, grade_code

client = openai_client()


def run_app(prompt, ticket):
    t0 = time.time()
    r = client.responses.create(model=OPENAI_MODEL, instructions=prompt + JSON_RULE, input=ticket,
                                temperature=0, max_output_tokens=400)
    return r.output_text, time.time() - t0


def grade_llm(ticket, reply):
    r = client.responses.create(model=OPENAI_SMART_MODEL, temperature=0, max_output_tokens=400,   # stronger judge
                                input=RUBRIC.format(ticket=ticket, reply=reply))
    return int("<verdict>PASS</verdict>" in r.output_text)


def evaluate(version):
    scores, lat = {k: [] for k in ("valid_json", "correct_label", "mentions", "short", "judge")}, []
    for t in TESTS:
        raw, dt = run_app(PROMPTS[version], t["input"]); lat.append(dt)
        g, out = grade_code(raw, t)
        g["judge"] = grade_llm(t["input"], out.reply) if out else 0
        for k, v in g.items(): scores[k].append(v)
    s = {k: round(statistics.mean(v), 2) for k, v in scores.items()}
    s["p95_latency_s"] = round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2)
    return s


for v in PROMPTS:
    print(v, evaluate(v))
