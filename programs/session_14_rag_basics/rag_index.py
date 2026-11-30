"""
Session 14 - The INDEXING pipeline (shared by both RAG apps):
   load PDFs -> extract text per page -> chunk with overlap -> embed -> store in Chroma

Local embeddings (free) are used here so indexing costs nothing; only answering calls the LLM.
Run directly to (re)build the index:  python rag_index.py
"""
import glob, os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "data", "docs")

ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path=os.path.join(HERE, "rag_db"))
collection = db.get_or_create_collection("docs", embedding_function=ef, metadata={"hnsw:space": "cosine"})


def load_pdfs(folder=DOCS_DIR):
    pages = []
    for path in sorted(glob.glob(os.path.join(folder, "*.pdf"))):
        for i, page in enumerate(PdfReader(path).pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"text": text, "source": os.path.basename(path), "page": i + 1})
    return pages


def chunk(text, size=800, overlap=150):
    """Split text into overlapping character windows (~200 tokens each)."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap          # overlap keeps facts at boundaries in both chunks
    return chunks


def build_index():
    ids, texts, metas = [], [], []
    for p in load_pdfs():
        for j, c in enumerate(chunk(p["text"])):
            ids.append(f'{p["source"]}-p{p["page"]}-c{j}')
            texts.append(c)
            metas.append({"source": p["source"], "page": p["page"]})    # metadata enables citations
    if ids:
        collection.upsert(ids=ids, documents=texts, metadatas=metas)
    print(f"Indexed {len(ids)} chunks from {DOCS_DIR}")


def retrieve(question, k=4):
    """QUERY side step 1: embed the question and return the top-k chunks."""
    if collection.count() == 0:
        build_index()
    r = collection.query(query_texts=[question], n_results=k)
    return list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))


def format_context(hits):
    return "\n".join(f'<document source="{m["source"]}" page="{m["page"]}">\n{t}\n</document>'
                     for t, m, _ in hits)


SYSTEM = ("Answer using ONLY the provided documents. If the answer is not in them, say "
          "\"I couldn't find that in the documents.\" Cite sources as [source p.page] after each claim.")

if __name__ == "__main__":
    build_index()
