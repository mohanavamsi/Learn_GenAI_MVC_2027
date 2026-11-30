"""
Session 15 - Part 2 - Compare chunking strategies on the same text.
  fixed-size  : every N characters (splits sentences)
  recursive   : split on paragraphs, then sentences, until chunks fit
  structural  : split on headings (Markdown "## ")

Run: python 01_chunking_strategies.py      (no API key needed)
"""
import re

TEXT = """## Leave policy
Full-time employees receive 24 days of paid leave per calendar year. Unused leave of up to 10 days may be carried forward.

## Sick leave
Employees get 12 days of sick leave. A medical certificate is required for absences of three or more consecutive days.

## Work from home
Employees may work from home up to 2 days per week with manager approval. VPN is mandatory."""


def fixed(text, size=120, overlap=20):
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]


def recursive(text, size=160, seps=("\n\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    if not any(s in text for s in seps):        # nothing left to split on (e.g. a long URL): cut by characters
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep = next(s for s in seps if s in text)
    out, cur = [], ""
    for piece in text.split(sep):
        cand = (cur + sep + piece) if cur else piece
        if len(cand) <= size:
            cur = cand
        else:
            if cur: out.append(cur)
            cur = piece if len(piece) <= size else ""
            if len(piece) > size: out += recursive(piece, size, seps[1:])
    return out + ([cur] if cur else [])


def structural(text):
    return [s.strip() for s in re.split(r"\n(?=## )", text)]


for name, fn in [("FIXED", fixed), ("RECURSIVE", recursive), ("STRUCTURAL", structural)]:
    chunks = fn(TEXT)
    print(f"\n===== {name}: {len(chunks)} chunks =====")
    for c in chunks:
        print("  |", c.replace("\n", " ")[:110])
