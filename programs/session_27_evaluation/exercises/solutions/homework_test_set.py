"""Session 27 homework - solution helper: measure agreement between an LLM judge and your own labels."""
human = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]     # your PASS(1)/FAIL(0) labels
judge = [1, 1, 0, 1, 1, 1, 1, 0, 0, 1]     # the LLM judge's labels on the same cases
agree = sum(h == j for h, j in zip(human, judge)) / len(human)
print(f"agreement: {agree:.0%}")
print("disagreements at cases:", [i for i, (h, j) in enumerate(zip(human, judge)) if h != j],
      "-> read them and refine the rubric until agreement is high (e.g. >85%).")
