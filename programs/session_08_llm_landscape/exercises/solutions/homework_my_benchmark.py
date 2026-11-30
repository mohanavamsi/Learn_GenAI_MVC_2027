"""Session 8 homework - solution: run a small benchmark against Gemini and record answers for manual scoring."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json, time
from common.config import gemini_client, gemini_config, GEMINI_MODEL

TESTS = [{"question": "What is 15% of 2,400?", "ideal": "360"},
         {"question": "Name the capital of Telangana.", "ideal": "Hyderabad"},
         {"question": "Is 97 a prime number? Answer yes or no.", "ideal": "yes"}]
client = gemini_client()
rows = []
for t in TESTS:
    t0 = time.time()
    ans = client.models.generate_content(model=GEMINI_MODEL, contents=t["question"], config=gemini_config(max_output_tokens=100)).text
    rows.append({**t, "answer": ans.strip(), "seconds": round(time.time() - t0, 2),
                 "auto_score": int(t["ideal"].lower() in ans.lower())})
print(json.dumps(rows, indent=2, ensure_ascii=False))
