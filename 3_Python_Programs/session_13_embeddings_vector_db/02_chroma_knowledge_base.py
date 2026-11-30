"""
Session 13 - Part 5, Demo 2 - A persistent ChromaDB knowledge base with metadata filters.

A vector database stores vector + original text + metadata, persists to disk,
and supports filters like "only IT documents".

Run: python 02_chroma_knowledge_base.py       (creates chroma_db/ next to this file)
"""
import pathlib
import chromadb
from chromadb.utils import embedding_functions

DB_DIR = pathlib.Path(__file__).with_name("chroma_db")                       # same place, wherever you run from
client = chromadb.PersistentClient(path=str(DB_DIR))                          # saved on disk
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
col = client.get_or_create_collection("helpdesk", embedding_function=ef,
                                      metadata={"hnsw:space": "cosine"})     # HNSW index, cosine distance

col.upsert(                                                                  # upsert = insert or update by id
    ids=["d1", "d2", "d3", "d4"],
    documents=["Employees get 24 days of paid leave per year.",
               "Laptops are refreshed every 3 years by the IT team.",
               "Expense claims must be submitted within 30 days.",
               "VPN is required when accessing internal tools remotely."],
    metadatas=[{"dept": "HR"}, {"dept": "IT"}, {"dept": "Finance"}, {"dept": "IT"}],
)

res = col.query(query_texts=["how many holidays do I get?"], n_results=2)
print("Holidays ->", res["documents"][0], "distances", [round(d, 3) for d in res["distances"][0]])

res = col.query(query_texts=["working from home security"], n_results=2, where={"dept": "IT"})   # metadata filter
print("Remote work (IT only) ->", res["documents"][0])
