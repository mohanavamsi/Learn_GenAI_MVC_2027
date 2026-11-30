"""Session 20 homework - solution helper: validate a chat-format JSONL dataset before training."""
import json, sys, pathlib

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[2] / "data" / "train.jsonl")
seen, problems = set(), 0
for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    msgs = json.loads(line)["messages"]
    roles = [m["role"] for m in msgs]
    if roles[-1] != "assistant": print(f"line {n}: last message must be from the assistant"); problems += 1
    if not all(m["content"].strip() for m in msgs): print(f"line {n}: empty content"); problems += 1
    key = msgs[-2]["content"].strip().lower()
    if key in seen: print(f"line {n}: duplicate question"); problems += 1
    seen.add(key)
print(f"{n} examples checked, {problems} problems found")
