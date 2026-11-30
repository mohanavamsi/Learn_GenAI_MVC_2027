"""
Session 4 - Part 3 - Byte Pair Encoding (BPE) from scratch.

BPE starts from characters and repeatedly merges the MOST FREQUENT adjacent pair.
Frequent words become single tokens; rare words are built from pieces.

Run: python 01_bpe_from_scratch.py      (no API key needed)
"""
from collections import Counter

corpus = "low low low lower lowest newer newest wider widest".split()
# STEP 1: represent each word as a tuple of characters + an end-of-word marker
words = Counter(tuple(w) + ("</w>",) for w in corpus)


def most_frequent_pair(words):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs.most_common(1)[0] if pairs else None


def merge(words, pair):
    merged = {}
    for word, freq in words.items():
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1]); i += 2      # join the pair into one symbol
            else:
                out.append(word[i]); i += 1
        merged[tuple(out)] = freq
    return merged


# STEP 2: do 8 merges and watch the vocabulary grow
for step in range(1, 9):
    pair, count = most_frequent_pair(words)
    words = merge(words, pair)
    print(f"merge {step}: {pair[0]!r} + {pair[1]!r} (seen {count}x)")

print("\nFinal tokenization of the corpus:")
for word in words:
    print("  ", " | ".join(word))
