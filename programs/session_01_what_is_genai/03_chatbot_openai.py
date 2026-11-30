"""
Session 1 - Part 5 - A tiny command-line chatbot with memory (OpenAI).

KEY LESSON: the model has NO memory of its own.
We keep a "history" list and send the whole conversation every time.
(Session 12 explains why this makes long chats more expensive.)

Run: python 03_chatbot_openai.py      (type 'quit' to exit)
Try: "My name is Vamsi."  then  "What is my name?"
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import openai_client, OPENAI_MODEL

client = openai_client()
history = []    # list of {"role": ..., "content": ...} messages = the conversation memory

print("MVC GenAI Chatbot (OpenAI) - type 'quit' to exit")
while True:
    user = input("\nYou: ").strip()
    if user.lower() in {"quit", "exit"}:
        break
    if not user:                                               # ignore an empty Enter
        continue
    history.append({"role": "user", "content": user})        # STEP 1: remember the user turn

    r = client.responses.create(
        model=OPENAI_MODEL,
        instructions="You are a friendly tutor for the MVC GenAI course. Keep answers short.",  # system prompt
        input=history,                                         # STEP 2: send the FULL history
        max_output_tokens=500,
    )
    reply = r.output_text
    history.append({"role": "assistant", "content": reply})  # STEP 3: remember the bot turn
    print("Bot:", reply, f"\n   [input tokens this turn: {r.usage.input_tokens}]")
