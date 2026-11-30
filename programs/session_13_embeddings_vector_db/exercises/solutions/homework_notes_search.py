"""Session 13 homework - solution: compare two embedding models on the same notes."""
from sentence_transformers import SentenceTransformer, util

notes = ["Transformers use self-attention", "LoRA trains small adapter matrices", "RAG retrieves documents first",
         "Temperature controls randomness", "Embeddings map text to vectors", "BM25 is a keyword ranking method"]
query = "how do language models look at other words?"
for name in ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]:
    m = SentenceTransformer(name)
    scores = util.cos_sim(m.encode(query), m.encode(notes))[0]
    top = [notes[int(i)] for i in scores.argsort(descending=True)[:3]]
    print(f"{name}: {top}")
