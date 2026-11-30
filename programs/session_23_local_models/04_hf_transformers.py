"""
Session 23 - Part 5, Demo 5 - Run a model directly with Hugging Face Transformers (Python only, no server).
Run: python 04_hf_transformers.py     (needs torch + transformers; ~3 GB download once)
"""
from transformers import pipeline

chat = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
out = chat([{"role": "user", "content": "Name 3 uses of local LLMs."}], max_new_tokens=120)
print(out[0]["generated_text"][-1]["content"])
