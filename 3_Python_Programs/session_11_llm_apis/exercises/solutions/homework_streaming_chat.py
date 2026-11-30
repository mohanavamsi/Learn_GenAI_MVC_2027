"""Session 11 homework - solution (Gemini): streaming chat with usage after each turn."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()
chat = client.chats.create(model=GEMINI_MODEL, config=gemini_config(max_output_tokens=500))
while (q := input("\nYou: ").strip()) not in ("", "quit"):
    usage = None
    print("Bot: ", end="")
    for chunk in chat.send_message_stream(q):
        print(chunk.text or "", end="", flush=True)
        usage = chunk.usage_metadata or usage
    if usage:
        print(f"\n  [tokens: {usage.prompt_token_count} in / {usage.candidates_token_count} out]")
