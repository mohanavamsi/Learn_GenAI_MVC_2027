"""
Session 5 - Part 4 - Bahdanau-style attention in 20 lines (NumPy).

The decoder scores every encoder state, softmaxes the scores into weights,
and builds a custom context vector for the current step.

Run: python 02_attention_intuition.py
"""
import numpy as np

source = ["I", "love", "AI"]
encoder_states = np.array([[1.0, 0.2, 0.0, 0.1],     # "I"     (one hidden vector per source word)
                           [0.1, 1.0, 0.3, 0.0],     # "love"
                           [0.0, 0.2, 1.0, 0.8]])    # "AI"

# Pretend the decoder is about to generate "l'IA" - its state resembles the state of "AI"
decoder_state = np.array([0.1, 0.3, 2.0, 1.5])

scores = encoder_states @ decoder_state                      # STEP 1: relevance scores
weights = np.exp(scores) / np.exp(scores).sum()              # STEP 2: softmax -> weights
context = weights @ encoder_states                           # STEP 3: weighted sum

for w, a in zip(source, weights):
    print(f"{w:>5}: {a:.2f} {'#' * int(a * 40)}")
print("context vector:", context.round(2))
