"""
Session 22 - Part 6 - Build DPO preference pairs with an AI judge (RLAIF-style, OpenAI).

For each prompt: get two answers (strict + casual style), ask a judge which better follows our
principles - in BOTH orders, keeping only consistent verdicts (removes position bias).
Output: data/prefs.jsonl (REPLACES the 8 sample pairs shipped with the course)  {"prompt": [...], "chosen": [...], "rejected": [...]}

Run: python 01_make_preferences_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
PRINCIPLES = "Prefer responses that are accurate, clear for beginners, and concise."
PROMPTS = ["Explain recursion to a beginner.", "What is an API?", "Why do we normalize data?",
           "What is a GPU?", "Explain overfitting.", "What does a compiler do?"]
ask = lambda p, style: client.responses.create(model=OPENAI_MODEL, input=p, instructions=style,
                                               max_output_tokens=200, temperature=1).output_text


def judge(p, a, b):
    out = client.responses.create(model=OPENAI_MODEL, temperature=0, max_output_tokens=5, input=(
        f"<principles>{PRINCIPLES}</principles>\n<prompt>{p}</prompt>\n<response_a>{a}</response_a>\n"
        f"<response_b>{b}</response_b>\nWhich response better follows the principles? Answer only A or B.")).output_text
    return out.strip().upper()[:1]


rows = []
for p in PROMPTS:
    a = ask(p, "Answer simply in 2-3 sentences with an everyday example.")
    b = ask(p, "Answer with formal technical jargon in one dense sentence.")
    v1, v2 = judge(p, a, b), judge(p, b, a)              # both orders
    if v1 == "A" and v2 == "B":   chosen, rejected = a, b
    elif v1 == "B" and v2 == "A": chosen, rejected = b, a
    else:
        print("inconsistent verdict, skipped:", p); continue
    rows.append({"prompt": [{"role": "user", "content": p}], "chosen": [{"role": "assistant", "content": chosen}],
                 "rejected": [{"role": "assistant", "content": rejected}]})
out = data_path(__file__, "prefs.jsonl"); out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
print(f"Wrote {len(rows)} preference pairs to {out}")
