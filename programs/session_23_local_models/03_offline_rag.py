"""
Session 23 - Part 5, Demo 4 - Fully OFFLINE RAG: local embeddings + local LLM.
Try it: turn off your Wi-Fi and run it - it still works!

Setup: ollama pull nomic-embed-text   and   ollama pull llama3.2
Run:   python 03_offline_rag.py       (uses data/private_notes.txt)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import chromadb, ollama
from common.config import OLLAMA_MODEL, data_path


def embed(texts):
    return ollama.embed(model="nomic-embed-text", input=texts)["embeddings"]


docs = [d for d in data_path(__file__, "private_notes.txt").read_text(encoding="utf-8").split("\n\n") if d.strip()]
col = chromadb.PersistentClient(str(data_path(__file__, "offline_db"))).get_or_create_collection("notes")
if col.count() == 0:
    col.add(ids=[str(i) for i in range(len(docs))], documents=docs, embeddings=embed(docs))

while (q := input("\nQuestion (blank to quit): ").strip()):
    hits = col.query(query_embeddings=embed([q]), n_results=3)["documents"][0]
    r = ollama.chat(model=OLLAMA_MODEL, messages=[
        {"role": "system", "content": "Answer only from the context. If it's not there, say so."},
        {"role": "user", "content": "<context>\n" + "\n---\n".join(hits) + f"\n</context>\n\nQuestion: {q}"}])
    print(r["message"]["content"])
