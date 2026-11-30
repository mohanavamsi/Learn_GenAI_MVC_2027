"""
Session 12 - Part 6, Demo 3 - Conversation memory with summarisation (Gemini).

Every turn resends the whole history, so each turn costs more input tokens than the last.
When the history gets long we replace the OLD turns with a running SUMMARY and keep the
last 2 exchanges word for word. (Gemini uses role "model", not "assistant", and "parts".)

Run:      python 03_memory_compaction_gemini.py      (chat; type quit or press Enter on an empty line to stop)
Expected: input tokens grow each turn, then drop after "[compacted ...]" appears.
Try:      tell it your name early, chat for 5+ turns, then ask "what is my name?"
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()
MAX_MESSAGES = 8                    # compact when the history is longer than this
summary, history = "", []


def msg(role, text):
    """One Gemini message: a role and a list of parts."""
    return types.Content(role=role, parts=[types.Part(text=text)])


def compact():
    """Fold the old messages into the summary; keep the last 4 messages (2 exchanges) as they are."""
    global summary, history
    old, history = history[:-4], history[-4:]
    text = "\n".join(f"{m.role}: {m.parts[0].text}" for m in old)
    summary = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(max_output_tokens=300), contents=(
        f"Previous summary:\n{summary}\n\nNew turns:\n{text}\n\n"
        "Update the summary. Keep facts about the user, decisions and open questions.")).text
    print(f"\n[compacted {len(old)} messages into a summary]")


while (q := input("\nYou: ").strip()) not in ("", "quit"):
    history.append(msg("user", q))
    r = client.models.generate_content(model=GEMINI_MODEL, contents=history, config=gemini_config(
        max_output_tokens=400,
        system_instruction=f"You are a helpful assistant.\n<conversation_summary>{summary}</conversation_summary>"))
    reply = r.text or "(no answer)"
    history.append(msg("model", reply))
    print("Bot:", reply, f"\n[input tokens: {r.usage_metadata.prompt_token_count}]")
    if len(history) > MAX_MESSAGES:
        compact()
