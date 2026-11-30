"""
Session 23 - Part 5, Demos 1-2 - Run a model locally with Ollama (no API key, no internet after download).

Setup:  install Ollama from https://ollama.com   then:   ollama pull llama3.2
Run:    python 01_ollama_basics.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import ollama
from common.config import OLLAMA_MODEL

# 1. one request
r = ollama.chat(model=OLLAMA_MODEL, messages=[
    {"role": "system", "content": "You are a concise tutor."},
    {"role": "user", "content": "Explain quantization in 3 sentences."}])
print(r["message"]["content"])

# 2. streaming
print()
for chunk in ollama.chat(model=OLLAMA_MODEL, stream=True,
                         messages=[{"role": "user", "content": "Write a haiku about GPUs."}]):
    print(chunk["message"]["content"], end="", flush=True)
print()
