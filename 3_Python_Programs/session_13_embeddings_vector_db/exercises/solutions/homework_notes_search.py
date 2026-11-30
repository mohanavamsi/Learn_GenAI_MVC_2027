"""
Session 13 homework - solution: semantic search over your notes with Chroma + metadata, two embedding models.

  1. notes go into a Chroma collection with a "category" metadata field
  2. query WITH and WITHOUT a metadata filter
  3. compare the top-3 results of two embedding models

Run: python homework_notes_search.py      (no API key; the 2nd model is a ~420 MB download the first time)
Use your own notes: put one note per line in my_notes.txt next to this file, written as  category | note text
"""
import pathlib
import chromadb
from chromadb.utils import embedding_functions

HERE = pathlib.Path(__file__).parent
SAMPLE = [("architecture", "Transformers use self-attention to let every word look at every other word"),
          ("architecture", "Positional encodings tell the model the order of the tokens"),
          ("fine-tuning", "LoRA trains small adapter matrices instead of all the weights"),
          ("fine-tuning", "QLoRA loads the base model in 4-bit to save GPU memory"),
          ("rag", "RAG retrieves relevant documents first, then lets the LLM answer from them"),
          ("rag", "BM25 is a keyword ranking method that catches exact terms like error codes"),
          ("prompting", "Temperature controls how random the generated text is"),
          ("prompting", "Few-shot examples show the model the exact output format"),
          ("basics", "Embeddings map text to vectors so similar meanings are close together")]


# STEP 1: load notes (your file if it exists, else the sample)
my_file = HERE / "my_notes.txt"
if my_file.exists():
    notes = [tuple(part.strip() for part in line.split("|", 1)) for line in my_file.read_text(encoding="utf-8").splitlines()
             if "|" in line]
else:
    notes = SAMPLE
print(f"{len(notes)} notes loaded")

query = "how do language models look at other words?"
for model_name in ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]:
    # STEP 2: one in-memory collection per embedding model (vectors from different models must never be mixed)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    col = chromadb.EphemeralClient().get_or_create_collection(f"notes_{model_name.replace('-', '_')}",
                                                              embedding_function=ef, metadata={"hnsw:space": "cosine"})
    col.add(ids=[str(i) for i in range(len(notes))], documents=[n for _, n in notes],
            metadatas=[{"category": c} for c, _ in notes])

    # STEP 3: search everything, then only one category (metadata filter)
    everything = col.query(query_texts=[query], n_results=3)["documents"][0]
    only_rag = col.query(query_texts=["how do I find the right documents?"], n_results=2,
                         where={"category": "rag"})["documents"][0]
    print(f"\n=== {model_name} ===")
    print("top 3 (no filter):  ", everything)
    print("top 2 (category=rag):", only_rag)
