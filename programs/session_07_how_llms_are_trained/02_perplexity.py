"""
Session 7 - Part 6, Demo 3 - Measure perplexity with GPT-2 (local, free).

Perplexity = exp(average next-token loss) = "how surprised the model is".
Grammatical text -> low perplexity. Scrambled text -> high perplexity.

Run: python 02_perplexity.py     (needs torch + transformers; downloads GPT-2 ~500 MB once)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

for s in ["The cat sat on the mat.", "Mat the on sat cat the.", "Hyderabad is a city in India."]:
    ids = tok(s, return_tensors="pt").input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss            # labels=ids -> next-token cross-entropy
    print(f"{s:32} loss={loss.item():5.2f}  perplexity={torch.exp(loss).item():8.1f}")
