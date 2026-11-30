"""
Session 1 - Part 5 - A tiny command-line chatbot with memory (Gemini).

The Gemini SDK has a "chat" helper that stores the history for us.
It still sends the whole conversation to the model on every turn,
exactly like the manual history list in 03_chatbot_openai.py.

Run: python 03_chatbot_gemini.py      (type 'quit' to exit)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

client = gemini_client()

# STEP 1: create a chat session with a system instruction (the "system prompt").
chat = client.chats.create(
    model=GEMINI_MODEL,
    config=gemini_config(
        system_instruction="You are a friendly tutor for the MVC GenAI course. Keep answers short.",
        max_output_tokens=500,
    ),
)

print("MVC GenAI Chatbot (Gemini) - type 'quit' to exit")
while True:
    user = input("\nYou: ").strip()
    if user.lower() in {"quit", "exit"}:
        break
    if not user:                                      # ignore an empty Enter
        continue
    r = chat.send_message(user)                       # STEP 2: history is attached automatically
    print("Bot:", r.text, f"\n   [input tokens this turn: {r.usage_metadata.prompt_token_count}]")

# STEP 3: the "memory" is just a list of messages.
print("\nStored history has", len(chat.get_history()), "messages.")
