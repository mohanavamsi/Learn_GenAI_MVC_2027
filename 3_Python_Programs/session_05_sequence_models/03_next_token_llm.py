"""
Session 5 - Part 5 - From your LSTM to a real language model: look inside next-token prediction.

Your character LSTM (01_char_lstm.py) predicts the next CHARACTER. A real LLM does the same job with
TOKENS and far more training. Here we open GPT-2 (a small, free, local model) and print the probability
of every candidate next token - the exact thing temperature and sampling act on (Sessions 1-2).

Run:      python 03_next_token_llm.py      (needs torch + transformers; downloads GPT-2 ~500 MB once; no API key)
Expected: the top 8 next tokens with probabilities, then a sentence built one token at a time.
Try:      change PROMPT, or set TEMPERATURE to 0.3 and 1.5 and watch the probabilities sharpen or flatten.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "The best way to learn programming is to"
TEMPERATURE = 1.0

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()


def next_token_probs(text, temperature=TEMPERATURE):
    """Logits for the next token -> softmax -> probabilities (Session 2's softmax, at real scale)."""
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1]               # scores for ALL ~50,000 tokens in the vocabulary
    return torch.softmax(logits / temperature, dim=-1)


# STEP 1: what could come next, and how likely is each option?
probs = next_token_probs(PROMPT)
top = torch.topk(probs, 8)
print(f"PROMPT: {PROMPT!r}\nTop next tokens (vocabulary size {len(probs):,}):")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode(int(i))!r:14} {float(p):6.1%}  {'#' * int(float(p) * 60)}")

# STEP 2: generation is just this step in a loop - pick a token, append it, predict again
torch.manual_seed(0)
text = PROMPT
print(f"\nGenerating one token at a time (sampled at temperature {TEMPERATURE}):")
for _ in range(12):
    probs = next_token_probs(text)
    choice = int(torch.multinomial(probs, 1))           # sampling: likely tokens win more often, not always
    text += tok.decode(choice)
    print(f"  + {tok.decode(choice)!r:14} (p = {float(probs[choice]):.2f})")
print("\nRESULT:", text)
