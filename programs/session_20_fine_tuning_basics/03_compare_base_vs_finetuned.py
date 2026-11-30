"""
Session 20 - Part 5 - Base model vs fine-tuned model on questions NOT in the training data.
The fine-tuned model should follow the 3-line MVC style without being told.

Run: python 03_compare_base_vs_finetuned.py
"""
from transformers import pipeline

QUESTIONS = ["What is a learning rate?", "What is a Transformer?"]
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "outputs/mvc-tutor-0.5b"]:
    gen = pipeline("text-generation", model=name)
    print(f"\n========== {name} ==========")
    for q in QUESTIONS:
        out = gen([{"role": "user", "content": q}], max_new_tokens=150, do_sample=False)[0]["generated_text"][-1]["content"]
        print(f"\nQ: {q}\n{out}")
