title: NLP Basics - Tokens, Tokenization & Embeddings
module: Module 1 - Foundations

# Session Overview

Neural networks speak numbers; humans speak words. Natural Language Processing (NLP) is the bridge. Today we follow a sentence on its journey into a model: cleaned, split into **tokens**, mapped to **IDs**, and turned into **embedding vectors** that capture meaning. This pipeline is the front door of every LLM.

## Learning Objectives

- Understand the classic NLP pipeline and why it changed
- Compare word, character and subword tokenization
- Explain how Byte Pair Encoding (BPE) builds a vocabulary
- Understand one-hot encoding versus dense embeddings
- Explain Word2Vec intuition and the famous "king - man + woman" example
- Tokenize text with real LLM tokenizers and explore embeddings in Python

## Prerequisites

- Sessions 2-3 (vectors, cosine similarity, neural nets)
- `pip install tiktoken transformers sentence-transformers numpy`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Why LLMs struggle to count letters in "strawberry" |
| 05:00 - 15:00 | Classic NLP | Pipeline, bag-of-words, TF-IDF, limitations |
| 15:00 - 27:00 | Tokenization | Word vs char vs subword, BPE step by step |
| 27:00 - 37:00 | Embeddings | One-hot, dense vectors, Word2Vec, contextual embeddings |
| 37:00 - 50:00 | Hands-on | tiktoken, Hugging Face tokenizers, sentence embeddings |
| 50:00 - 55:00 | Pitfalls | Token costs across languages, bias in embeddings |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 5 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Here's a puzzle. Older chatbots famously failed at "How many r's are in strawberry?" These models can write poetry and code, so why fail at counting letters? Because the model never sees letters! It sees tokens, chunks like "str", "aw", "berry". Today you'll understand exactly how a model "sees" text, and that explains a lot of LLM quirks.

# Part 2 - Classic NLP (05:00 - 15:00)

## The traditional pipeline

1. **Cleaning:** lowercase, remove punctuation, HTML.
2. **Tokenization:** split into words.
3. **Stop-word removal:** drop "the", "is", "a".
4. **Stemming / lemmatization:** "running" becomes "run".
5. **Vectorization:** turn text into numbers.
6. **Model:** classifier such as Naive Bayes or logistic regression.

## Bag-of-Words and TF-IDF

**Bag-of-Words** counts how often each vocabulary word appears, ignoring order.

| Sentence | movie | great | boring | not |
|---|---|---|---|---|
| "great movie" | 1 | 1 | 0 | 0 |
| "boring movie" | 1 | 0 | 1 | 0 |
| "not great, boring" | 0 | 1 | 1 | 1 |

**TF-IDF** weighs words by how distinctive they are: frequent in this document but rare across all documents.

## Limitations that motivated modern NLP

- **Order is lost:** "dog bites man" = "man bites dog".
- **No meaning:** "good" and "great" are as different as "good" and "banana".
- **Huge sparse vectors:** one dimension per vocabulary word.
- **Unknown words:** a new word can't be represented at all.

# Part 3 - Tokenization (15:00 - 27:00)

**Tokenization** splits text into units called tokens, each mapped to an integer ID in a fixed **vocabulary**.

| Strategy | Example: "unbelievable!" | Pros | Cons |
|---|---|---|---|
| Word-level | ["unbelievable", "!"] | Intuitive | Huge vocabulary, unknown words |
| Character-level | ["u","n","b","e",...] | Tiny vocab, no unknowns | Very long sequences, little meaning per token |
| Subword (BPE, WordPiece, SentencePiece) | ["un", "believ", "able", "!"] | Balanced vocab size, handles any word | Splits can look odd |

Modern LLMs all use **subword tokenization** with vocabularies of roughly 30,000 to 250,000 tokens.

## Byte Pair Encoding (BPE) step by step

BPE starts from characters (or bytes) and repeatedly **merges the most frequent adjacent pair** into a new token.

```
Corpus: "low low low lower lowest"
Start:   l o w | l o w | l o w | l o w e r | l o w e s t
Step 1: most frequent pair "l o"  -> merge to "lo"
         lo w | lo w | lo w | lo w e r | lo w e s t
Step 2: most frequent pair "lo w" -> merge to "low"
         low | low | low | low e r | low e s t
Step 3: "e r" or "e s" ... continue until the vocabulary reaches the target size
```

Frequent words become single tokens; rare words are built from pieces.

> Rule of thumb for English: 1 token is about 4 characters, or roughly three-quarters of a word. 100 tokens is about 75 words. Remember this; it's how API pricing and context limits are measured.

## Special tokens

| Token | Purpose |
|---|---|
| `<bos>` / `<s>` | Beginning of sequence |
| `<eos>` / `</s>` | End of sequence: tells the model to stop |
| `<pad>` | Fills shorter sequences in a batch |
| `<unk>` | Unknown (rare with byte-level BPE) |
| Chat role markers | Mark where system, user and assistant turns begin |

# Part 4 - Embeddings (27:00 - 37:00)

## From IDs to vectors

A token ID like `4521` is just a label; the number itself means nothing. We convert it to a vector.

- **One-hot encoding:** a vector of length = vocab size with a single 1. Sparse, huge, and every word is equally distant from every other word.
- **Dense embedding:** a learned vector of a few hundred to a few thousand numbers. Similar words end up close together.

An **embedding layer** is just a big lookup table: a matrix with one row per token. Row 4521 is the vector for token 4521. The values are learned during training.

## Word2Vec (2013): meaning from context

> "You shall know a word by the company it keeps." - J.R. Firth, linguist, 1957

Word2Vec trains a small network to predict a word from its neighbors (or the neighbors from the word). As a side effect, words used in similar contexts get similar vectors. Famous result:

```
vector("king") - vector("man") + vector("woman")  ~=  vector("queen")
vector("Paris") - vector("France") + vector("Italy") ~= vector("Rome")
```

Directions in embedding space capture relationships like gender, tense or capital-of.

## Static vs contextual embeddings

The word "bank" in "river bank" and "bank account" gets the **same** Word2Vec vector. Modern models (BERT, GPT, Claude) produce **contextual embeddings**: the vector for each token is updated by attention (Session 6) to reflect its surrounding words.

| Type | Examples | Same word, different contexts |
|---|---|---|
| Static | Word2Vec, GloVe, FastText | Same vector |
| Contextual | BERT, GPT, modern LLMs | Different vectors |
| Sentence embeddings | Sentence-BERT, embedding APIs | One vector for a whole sentence or passage, used for search and RAG |

# Part 5 - Hands-on (37:00 - 50:00)

## Demo 1: See how GPT-style models tokenize

```
# 3_Python_Programs/session_04_nlp_tokens_embeddings/02_tokenizers_tiktoken.py
import tiktoken
enc = tiktoken.get_encoding("o200k_base")     # tokenizer used by recent OpenAI models

for text in ["Hello world!", "strawberry", "unbelievable",
             "Generative AI is amazing", "నమస్కారం", "    def foo():"]:
    ids = enc.encode(text)
    pieces = [enc.decode([i]) for i in ids]
    print(f"{text!r:30} -> {len(ids):2d} tokens {pieces}")
```

Show viewers: common English words are one token, rare words split, and non-English scripts such as Telugu use many more tokens per word. That means higher cost and less effective context for those languages.

## Demo 2: Hugging Face tokenizers

```
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
print(tok.tokenize("Tokenization is unbelievably important"))
# WordPiece marks continuation pieces with ##
print(tok("Hello MVC viewers!"))   # input_ids, attention_mask
```

## Demo 3: Sentence embeddings and semantic similarity

```
# Simplified from 3_Python_Programs/session_04_nlp_tokens_embeddings/04_semantic_similarity.py
from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer("all-MiniLM-L6-v2")   # small, free, runs on CPU

sentences = [
    "How do I reset my password?",
    "I forgot my login credentials",
    "What's the weather like today?",
    "Steps to change account password",
]
emb = model.encode(sentences, normalize_embeddings=True)
print("Embedding shape:", emb.shape)    # (4, 384)

scores = util.cos_sim(emb, emb)
for i, s in enumerate(sentences):
    best = scores[i].argsort(descending=True)[1]
    print(f"{s!r:40} most similar -> {sentences[best]!r} ({scores[i][best]:.2f})")
```

Key moment: "I forgot my login credentials" matches "How do I reset my password?" even though they share **no words**. That is semantic search, and it's the foundation of RAG in Sessions 13-15.

!! Optional extra: download GloVe vectors via `gensim.downloader` and demo `most_similar(positive=["king","woman"], negative=["man"])` live. Viewers love this one.

# Part 6 - Pitfalls (50:00 - 55:00)

- **Token inequality across languages:** the same sentence can cost 2-5x more tokens in Hindi, Telugu or Tamil than in English.
- **Letter-level tasks:** counting letters, reversing strings and rhyming are hard because the model sees tokens, not characters.
- **Numbers:** "12345" may split into odd pieces, one reason arithmetic was historically weak.
- **Bias in embeddings:** embeddings learned from web text can encode stereotypes (e.g. occupation-gender associations).
- **Tokenizer mismatch:** always use the tokenizer that matches the model; IDs aren't interchangeable.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Text becomes tokens, then token IDs, then embedding vectors.
- Subword tokenization (BPE) balances vocabulary size and flexibility.
- About 4 characters per token in English.
- Embeddings place similar meanings close together; modern ones are contextual.
- Sentence embeddings enable semantic search.

## Quiz

1. Why do modern LLMs use subword tokenization instead of whole words?
2. What does BPE merge at each step?
3. What's the problem with one-hot vectors?
4. Why is "bank" a problem for Word2Vec?
5. Roughly how many tokens is a 750-word English article?

### Answers

1. It keeps vocabulary manageable while still representing any word, including rare or new ones.
2. The most frequent adjacent pair of symbols.
3. They are huge, sparse and carry no notion of similarity.
4. Word2Vec gives one vector per word regardless of meaning; contextual embeddings fix this.
5. About 1,000 tokens.

## Homework

1. Tokenize a paragraph in English and in your native language; compare token counts.
2. Build a mini semantic search: embed 20 FAQ questions and return the closest one for a user query.
3. Implement 5 BPE merge steps by hand on a small corpus.

## Next session

> Now that words are vectors, how does a model read a sequence of them in order? In Session 5 we explore RNNs and LSTMs, and discover the exact limitation that led to attention and the Transformer. See you on MVC!
