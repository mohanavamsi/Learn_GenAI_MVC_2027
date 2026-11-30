title: Sequence Models - RNNs, LSTMs & Why Attention Was Needed
module: Module 1 - Foundations

# Session Overview

Language is a sequence: word order changes meaning. Before Transformers, the go-to architecture for sequences was the **Recurrent Neural Network (RNN)** and its upgrade, the **LSTM**. Today we learn how they work, build a character-level text generator, a real mini generative model, and see the bottlenecks that made researchers invent **attention**.

## Learning Objectives

- Explain why feed-forward networks struggle with sequences
- Understand the RNN hidden state and unrolling through time
- Understand vanishing gradients in RNNs and how LSTM/GRU gates help
- Explain the encoder-decoder (Seq2Seq) architecture and its bottleneck
- Understand the original idea of attention (Bahdanau, 2014)
- Train a character-level LSTM that generates text
- See a real LLM's next-token probabilities, and connect your LSTM to how ChatGPT-style models generate

## Prerequisites

- Sessions 3-4
- `pip install torch`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Predictive keyboard on your phone |
| 05:00 - 14:00 | RNNs | Hidden state, unrolling, BPTT |
| 14:00 - 21:00 | LSTM & GRU | Gates, cell state, long memory |
| 21:00 - 30:00 | Seq2Seq & attention | Encoder-decoder, the bottleneck, attention's fix |
| 30:00 - 50:00 | Hands-on | Character-level LSTM text generator; a real LLM's next-token probabilities (GPT-2) |
| 50:00 - 55:00 | Limitations | Why RNNs lost to Transformers |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 6 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Open the keyboard on your phone and type "I'll see you". It suggests "tomorrow" or "soon". That's a sequence model predicting the next word, a tiny cousin of ChatGPT. For years these suggestions were powered by RNNs and LSTMs. Today we'll build one ourselves and train it to write text, character by character.

# Part 2 - Recurrent Neural Networks (05:00 - 14:00)

## Why not a normal network?

A feed-forward network takes a fixed-size input and has no notion of order or memory. Sentences vary in length, and "not good" means the opposite of "good".

## The RNN idea: a loop with memory

An RNN reads one token at a time and keeps a **hidden state** `h`, a vector that summarizes everything seen so far.

```
h_t = tanh( W_x * x_t  +  W_h * h_(t-1)  +  b )
y_t = W_y * h_t
```

The **same weights** are used at every time step. Unrolled through time:

```
 x1        x2        x3        x4
  |         |         |         |
[RNN] --> [RNN] --> [RNN] --> [RNN] --> h4 (summary of the sentence)
  |         |         |         |
 y1        y2        y3        y4   (e.g. predicted next token at each step)
```

> Think of reading a book while keeping notes on a single sticky note. After every word, you update the note. The sticky note is the hidden state. The problem? It's a small sticky note, and by page 300 you've overwritten most of what happened on page 1.

## RNN task shapes

| Shape | Example |
|---|---|
| Many-to-one | Sentiment of a review |
| One-to-many | Image captioning |
| Many-to-many (same length) | Part-of-speech tagging; next-character prediction |
| Many-to-many (different length) | Translation (Seq2Seq) |

## Training: Backpropagation Through Time (BPTT)

We unroll the network and backpropagate through every time step. Gradients get multiplied by the same weight matrix again and again:

- If those factors are smaller than 1, the gradient **vanishes**: the network can't learn long-range dependencies.
- If they are larger than 1, the gradient **explodes**: training diverges (fixed by gradient clipping).

Example: "The **cat**, which my neighbor adopted from the shelter last spring after months of searching, **was** hungry." To choose "was" (not "were"), the model must remember "cat" across many words.

# Part 3 - LSTM and GRU (14:00 - 21:00)

The **Long Short-Term Memory** network (Hochreiter & Schmidhuber, 1997) adds a **cell state**: a conveyor belt that carries information across many steps with minimal change, controlled by **gates**.

| Gate | Question it answers | Mechanism |
|---|---|---|
| Forget gate | What old info should I erase? | Sigmoid (0 = forget, 1 = keep) times cell state |
| Input gate | What new info should I write? | Sigmoid times a tanh candidate |
| Output gate | What should I reveal as the hidden state now? | Sigmoid times tanh(cell state) |

Because the cell state is updated by *addition* rather than repeated multiplication, gradients flow much further back. The same idea later appears as **residual connections** in Transformers.

**GRU** (Gated Recurrent Unit, 2014) is a simplified LSTM with two gates (update and reset). It's faster and often performs similarly.

> LSTM upgrades the sticky note into a notebook with a smart editor: one rule decides what to erase, one decides what to write, and one decides what to read out loud right now.

# Part 4 - Seq2Seq and the Birth of Attention (21:00 - 30:00)

## Encoder-decoder

For translation (2014, Sutskever et al.):

1. The **encoder** LSTM reads the source sentence and compresses it into a final hidden vector, the **context vector**.
2. The **decoder** LSTM generates the translation word by word, starting from that context vector.

```
"I love AI"  -> [ENCODER] -> context vector (one fixed-size vector) -> [DECODER] -> "J'aime l'IA"
```

## The bottleneck

Squeezing a 50-word sentence into one fixed-size vector loses information. Translation quality dropped sharply for long sentences.

## Attention to the rescue (Bahdanau et al., 2014)

Instead of using only the final vector, let the decoder **look back at all encoder hidden states** at every step and decide which to focus on.

1. Score every encoder state against the current decoder state ("how relevant are you now?").
2. Softmax the scores into weights that sum to 1.
3. Take the weighted sum of encoder states: a custom context vector for this step.

```
Generating "l'IA":    attention weights over source ->  I: 0.05   love: 0.10   AI: 0.85
```

> Attention is like a translator glancing back at the right word in the original sentence, instead of trying to memorize the whole sentence first.

!! This is the cliffhanger for Session 6. In 2017 Google researchers asked: if attention is so powerful, do we need the recurrence at all? The answer, "Attention Is All You Need", gave us the Transformer.

# Part 5 - Hands-on: From a Character LSTM to a Real LLM (30:00 - 50:00)

We'll train an LSTM to predict the next character, then sample from it to generate new text. This is a real generative language model, just small.

```
# 3_Python_Programs/session_05_sequence_models/01_char_lstm.py
import torch, torch.nn as nn
torch.manual_seed(0)

text = open("input.txt", encoding="utf-8").read()   # any text: a book, your notes, song lyrics
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
vocab, seq_len, batch = len(chars), 100, 64
print(f"{len(text)} characters, vocab size {vocab}")

class CharLSTM(nn.Module):
    def __init__(self, vocab, emb=64, hidden=256, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, vocab)
    def forward(self, x, state=None):
        out, state = self.lstm(self.embed(x), state)
        return self.head(out), state

model = CharLSTM(vocab)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = nn.CrossEntropyLoss()

def get_batch():
    ix = torch.randint(len(data) - seq_len - 1, (batch,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])   # targets shifted by one
    return x, y

@torch.no_grad()
def generate(start="The ", n=300, temperature=0.8):
    model.eval()
    x = torch.tensor([[stoi[c] for c in start]])
    out, state = start, None
    logits, state = model(x, state)
    for _ in range(n):
        probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        out += itos[nxt]
        logits, state = model(torch.tensor([[nxt]]), state)
    model.train()
    return out

for step in range(2001):
    x, y = get_batch()
    logits, _ = model(x)
    loss = loss_fn(logits.reshape(-1, vocab), y.reshape(-1))
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # tame exploding gradients
    opt.step()
    if step % 500 == 0:
        print(f"\n=== step {step}  loss {loss.item():.3f} ===")
        print(generate())
```

## What to show on camera

1. At step 0 the output is random characters.
2. By step 500 it learns spaces and common short words.
3. By step 2000 it produces word-like text with the style of the source.
4. Try temperature 0.3 (repetitive) vs 1.2 (chaotic).

!! Good free text sources: Project Gutenberg (Shakespeare, Sherlock Holmes). For a fun channel moment, train it on your own video transcripts and let it "write" an MVC intro.

## A real LLM does exactly the same thing

Your LSTM predicts the next **character**. GPT-2, a small open model you can run on any laptop, predicts the
next **token**, with a vocabulary of 50,257 tokens. Same task, much bigger model. Let's look inside:

```
# 3_Python_Programs/session_05_sequence_models/03_next_token_llm.py  (the key part)
ids = tok(text, return_tensors="pt").input_ids
logits = model(ids).logits[0, -1]                     # a score for every token in the vocabulary
probs = torch.softmax(logits / temperature, dim=-1)   # Session 2's softmax, at real scale
choice = int(torch.multinomial(probs, 1))             # sampling: likely tokens win more often, not always
```

For "The best way to learn programming is to", GPT-2 gives `' learn'` 17.9%, `' get'` 4.6%, `' be'` 4.1%...
Generation is just that step in a loop: pick a token, append it, predict again. Every chatbot you will build
in this course does exactly this, billions of times a day.

!! Run 03_next_token_llm.py right after the LSTM demo and change TEMPERATURE to 0.3 and 1.5 live. This one picture links Session 2 (softmax and temperature), Session 5 (next-token prediction) and Session 7 (how LLMs are trained).

# Part 6 - Why RNNs Lost to Transformers (50:00 - 55:00)

| Limitation | Why it matters |
|---|---|
| Sequential processing | Token t needs token t-1 first, so you can't parallelize over the sequence; training on GPUs is slow |
| Long-range memory | Even LSTMs struggle beyond a few hundred tokens |
| Fixed-size state | All history squeezed into one vector |
| Scaling | Doesn't benefit from huge compute as cleanly as Transformers |

RNN-style ideas are not dead: **state-space models** (e.g. Mamba) and hybrid architectures revive recurrence for very long sequences with efficient memory. But the Transformer remains the dominant architecture for LLMs.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- RNNs process sequences step by step with a hidden state.
- Vanishing gradients limit RNN memory; LSTM gates and the cell state help.
- Seq2Seq compresses input into one vector, a bottleneck.
- Attention lets the decoder look at all input positions with learned weights.
- RNNs are slow to train because they can't be parallelized across time.

## Quiz

1. What is the role of the hidden state in an RNN?
2. Why do gradients vanish in long RNNs?
3. Name the three LSTM gates.
4. What is the Seq2Seq bottleneck?
5. In the char-LSTM, why are the targets the input shifted by one?

### Answers

1. It carries a summary of all previous inputs (memory) to the next step.
2. Backpropagation multiplies by the same factors many times; values below 1 shrink toward zero.
3. Forget, input and output gates.
4. The entire input sequence is compressed into one fixed-size context vector.
5. Because the task is predicting the next character at every position.

## Homework

1. Train the char-LSTM on a text of your choice and share your funniest generated sample in the comments.
2. Swap `nn.LSTM` for `nn.GRU` and compare loss after 2000 steps.
3. Write a one-paragraph explanation of attention for a friend with no tech background.

## Next session

> Session 6 is the big one: the Transformer. Self-attention, queries, keys and values, multi-head attention, positional encoding. We'll build a self-attention layer from scratch. This is THE architecture behind GPT, Claude, Gemini and Llama. Don't miss it on MVC!
