"""Session 15 homework - solution: measure recall@4 for several chunk sizes (local only, no API)."""
import json, pathlib, sys
here = pathlib.Path(__file__).resolve()
sys.path.append(str(here.parents[3] / "session_14_rag_basics"))
import chromadb
import rag_index as ri

tests = [t for t in json.loads((here.parents[2] / "data" / "rag_tests.json").read_text()) if t.get("source")]
for size in (300, 800, 1200):
    col = chromadb.EphemeralClient().get_or_create_collection(f"s{size}", embedding_function=ri.ef)
    ids, docs, metas = [], [], []
    for p in ri.load_pdfs():
        for j, c in enumerate(ri.chunk(p["text"], size=size, overlap=size // 5)):
            ids.append(f'{p["source"]}{p["page"]}{j}'); docs.append(c); metas.append({"source": p["source"], "page": p["page"]})
    col.add(ids=ids, documents=docs, metadatas=metas)
    hits = 0
    for t in tests:
        r = col.query(query_texts=[t["question"]], n_results=min(4, len(ids)))
        hits += any(m["source"] == t["source"] and m["page"] == t["page"] for m in r["metadatas"][0])
    print(f"chunk size {size:5}: {len(ids):3} chunks, recall@4 = {hits / len(tests):.2f}")
