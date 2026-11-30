"""
Session 12 - Part 6, Demo 3 - Conversation memory with summarisation (OpenAI).

Every turn resends the history, so cost grows. When the history gets long we replace
old turns with a running SUMMARY (made by the model itself) and keep the last 2 exchanges verbatim.

Run:      python 03_memory_compaction_openai.py      (chat; type quit or press Enter on an empty line to stop)
Expected: input tokens grow each turn, then drop after "[compacted ...]" appears.
Try:      tell it your name early, chat for 5+ turns, then ask "what is my name?"
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
MAX_MESSAGES = 8
summary, history = "", []


def compact():
    global summary, history
    old, history = history[:-4], history[-4:]
    text = "\n".join(f"{m['role']}: {m['content']}" for m in old)
    summary = client.responses.create(model=OPENAI_MODEL, max_output_tokens=300, input=(
        f"Previous summary:\n{summary}\n\nNew turns:\n{text}\n\n"
        "Update the summary. Keep facts about the user, decisions and open questions.")).output_text
    print(f"\n[compacted {len(old)} messages into a summary]")


while (q := input("\nYou: ").strip()) not in ("", "quit"):
    history.append({"role": "user", "content": q})
    r = client.responses.create(model=OPENAI_MODEL, max_output_tokens=400, input=history,
                                instructions=f"You are a helpful assistant.\n<conversation_summary>{summary}</conversation_summary>")
    history.append({"role": "assistant", "content": r.output_text})
    print("Bot:", r.output_text, f"\n[input tokens: {r.usage.input_tokens}]")
    if len(history) > MAX_MESSAGES:
        compact()
