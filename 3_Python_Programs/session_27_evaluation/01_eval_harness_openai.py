"""
Session 27 - Part 5 - An eval harness comparing two prompt versions (OpenAI).

For each test: run the app -> code graders -> LLM judge (rubric, reasoning first) -> metrics table.
Use this before every prompt/model change (--min-judge turns it into a CI gate); fail CI if metrics drop.

Run: python 01_eval_harness_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import argparse, statistics, time
from common.config import openai_client, OPENAI_MODEL, OPENAI_SMART_MODEL
from eval_data import TESTS, PROMPTS, JSON_RULE, RUBRIC, grade_code

client = openai_client()


def run_app(prompt, ticket):
    t0 = time.time()
    r = client.responses.create(model=OPENAI_MODEL, instructions=prompt + JSON_RULE, input=ticket,
                                temperature=0, max_output_tokens=400)
    return r.output_text or "", time.time() - t0


def grade_llm(ticket, reply):
    r = client.responses.create(model=OPENAI_SMART_MODEL, temperature=0, max_output_tokens=400,   # stronger judge
                                input=RUBRIC.format(ticket=ticket, reply=reply))
    return int("<verdict>PASS</verdict>" in (r.output_text or ""))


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


# STEP 4: the quality gate for CI (Session 29). With no flags, this just prints the scores.
#   python 01_eval_harness_openai.py --min-judge 0.8 --min-label 0.8
# exits with code 1 when the LATEST prompt version scores below a threshold, so the CI build fails.
parser = argparse.ArgumentParser()
parser.add_argument("--min-judge", type=float, help="minimum LLM-judge pass rate for the latest prompt (0-1)")
parser.add_argument("--min-label", type=float, help="minimum label accuracy for the latest prompt (0-1)")
gate = parser.parse_args()

results = {}
for v in PROMPTS:
    results[v] = evaluate(v)
    print(v, results[v])

latest = list(PROMPTS)[-1]
failed = [f"{name} {results[latest][key]:.2f} < {minimum}"
          for name, key, minimum in (("judge", "judge", gate.min_judge), ("label accuracy", "correct_label", gate.min_label))
          if minimum is not None and results[latest][key] < minimum]
if failed:
    print(f"\nQUALITY GATE FAILED for {latest}: " + "; ".join(failed))
    sys.exit(1)                                     # a non-zero exit code makes CI mark the build as failed
if gate.min_judge is not None or gate.min_label is not None:
    print(f"\nQuality gate passed for {latest}.")
