"""
Session 27 - Part 5 - An eval harness comparing two prompt versions (Gemini).

For each test: run the app -> code graders -> LLM judge (rubric, reasoning first) -> metrics table.
Code graders are cheap and exact (valid JSON? right label? short enough?); the judge checks quality.
Use this before every prompt/model change (--min-judge turns it into a CI gate), and fail CI if metrics drop (Session 29).

Run:      python 01_eval_harness_gemini.py      (2 requests per test x 6 tests x 2 versions = 24)
Expected: one line of scores for v1 and one for v2 - v2 should win on most metrics.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import argparse, statistics, time
from common.config import gemini_client, gemini_config, GEMINI_MODEL
from eval_data import TESTS, PROMPTS, JSON_RULE, RUBRIC, grade_code

client = gemini_client()


def run_app(prompt, ticket):
    """STEP 1: the app under test - returns the raw reply and how long it took."""
    t0 = time.time()
    r = client.models.generate_content(model=GEMINI_MODEL, contents=ticket,
        config=gemini_config(system_instruction=prompt + JSON_RULE, temperature=0, max_output_tokens=400))
    return r.text or "", time.time() - t0


def grade_llm(ticket, reply):
    """STEP 3: the LLM judge - PASS/FAIL against the rubric in eval_data.py."""
    r = client.models.generate_content(model=GEMINI_MODEL, contents=RUBRIC.format(ticket=ticket, reply=reply),
                                       config=gemini_config(temperature=0, max_output_tokens=600))
    return int("<verdict>PASS</verdict>" in (r.text or ""))


def evaluate(version):
    scores, lat = {k: [] for k in ("valid_json", "correct_label", "mentions", "short", "judge")}, []
    for t in TESTS:
        raw, dt = run_app(PROMPTS[version], t["input"]); lat.append(dt)
        g, out = grade_code(raw, t)                    # STEP 2: code-based graders
        g["judge"] = grade_llm(t["input"], out.reply) if out else 0
        for k, v in g.items(): scores[k].append(v)
    s = {k: round(statistics.mean(v), 2) for k, v in scores.items()}
    s["p95_latency_s"] = round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2)
    return s


# STEP 4: the quality gate for CI (Session 29). With no flags, this just prints the scores.
#   python 01_eval_harness_gemini.py --min-judge 0.8 --min-label 0.8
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
