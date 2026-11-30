"""
Session 7 - Part 6, Demo 1 - Base model vs instruct model (local, free).

A BASE model only continues text. An INSTRUCT model was further trained (SFT + preference
tuning) to follow instructions. Same size, same pretraining - very different behaviour.

Run: python 03_base_vs_instruct.py     (needs torch + transformers; ~2 GB download once)
"""
from transformers import pipeline

prompt = "What is the capital of France?"

base = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B")
out = base(prompt, max_new_tokens=40, do_sample=False)[0]["generated_text"]
print("BASE MODEL:\n", out, "\n")

inst = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")
msgs = [{"role": "user", "content": prompt}]                      # chat format
out = inst(msgs, max_new_tokens=40, do_sample=False)[0]["generated_text"][-1]["content"]
print("INSTRUCT MODEL:\n", out)
