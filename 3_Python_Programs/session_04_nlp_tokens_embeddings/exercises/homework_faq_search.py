"""
Session 4 homework: a mini semantic search over FAQ questions.

TODO:
  1. Write 10+ FAQ questions in the FAQ list.
  2. Embed them once with SentenceTransformer("all-MiniLM-L6-v2").
  3. In a loop, read a user query, embed it, and print the 3 most similar FAQs with scores.
"""
FAQ = [
    "How do I reset my password?",
    # TODO: add more
]
