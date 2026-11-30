"""
Session 4 - Part 5, Demo 1 - How GPT-style models see text (tiktoken).

What you'll see:
  * common English words are 1 token
  * rare words split into pieces
  * Telugu/Hindi use MANY more tokens (higher cost, less effective context)
  * this is why "count the r's in strawberry" was hard for LLMs

Run: python 02_tokenizers_tiktoken.py
"""
import sys
import tiktoken

sys.stdout.reconfigure(encoding="utf-8")     # lets the Windows console print Telugu/Hindi

enc = tiktoken.get_encoding("o200k_base")     # tokenizer used by recent OpenAI models

texts = ["Hello world!", "strawberry", "unbelievable", "Generative AI is amazing",
         "నమస్కారం, మీరు ఎలా ఉన్నారు?", "नमस्ते, आप कैसे हैं?", "    def foo():"]
for text in texts:
    ids = enc.encode(text)                                  # text -> token IDs
    pieces = [enc.decode([i]) for i in ids]                 # each ID back to its text piece
    print(f"{len(ids):3d} tokens | {text!r:34} -> {pieces}")

print("\nRule of thumb for English: 1 token ~ 4 characters ~ 0.75 words.")
