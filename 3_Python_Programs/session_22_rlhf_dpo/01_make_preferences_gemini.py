"""
Session 22 - Part 6 - Build DPO preference pairs with an AI judge (RLAIF-style, Gemini).

For each prompt: get two answers (simple style + jargon style), then ask a judge which better
follows our principles - in BOTH orders, keeping only consistent verdicts (removes position bias).
Output: data/prefs.jsonl (REPLACES the 8 sample pairs shipped with the course)  {"prompt": [...], "chosen": [...], "rejected": [...]} for 02_dpo_train.py

Run:      python 01_make_preferences_gemini.py      (24 requests: 4 per prompt - more than one
          model's free daily limit; remove a few PROMPTS on the free tier)
Expected: "Wrote N preference pairs" (inconsistent verdicts are skipped and printed).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

client = gemini_client()
PRINCIPLES = "Prefer responses that are accurate, clear for beginners, and concise."
PROMPTS = ["Explain recursion to a beginner.", "What is an API?", "Why do we normalize data?",
           "What is a GPU?", "Explain overfitting.", "What does a compiler do?"]
# STEP 1: two candidate answers in different styles
ask = lambda p, style: client.models.generate_content(model=GEMINI_MODEL, contents=p,
        config=gemini_config(system_instruction=style, max_output_tokens=200, temperature=1)).text


def judge(p, a, b):
    """STEP 2: an AI judge picks A or B according to PRINCIPLES."""
    out = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(temperature=0, max_output_tokens=5), contents=(
        f"<principles>{PRINCIPLES}</principles>\n<prompt>{p}</prompt>\n<response_a>{a}</response_a>\n"
        f"<response_b>{b}</response_b>\nWhich response better follows the principles? Answer only A or B.")).text
    return (out or "").strip().upper()[:1]


rows = []
for p in PROMPTS:
    a = ask(p, "Answer simply in 2-3 sentences with an everyday example.")
    b = ask(p, "Answer with formal technical jargon in one dense sentence.")
    v1, v2 = judge(p, a, b), judge(p, b, a)              # STEP 3: ask in both orders
    if v1 == "A" and v2 == "B":   chosen, rejected = a, b
    elif v1 == "B" and v2 == "A": chosen, rejected = b, a
    else:
        print("inconsistent verdict, skipped:", p); continue
    rows.append({"prompt": [{"role": "user", "content": p}], "chosen": [{"role": "assistant", "content": chosen}],
                 "rejected": [{"role": "assistant", "content": rejected}]})
out = data_path(__file__, "prefs.jsonl"); out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
print(f"Wrote {len(rows)} preference pairs to {out}")
