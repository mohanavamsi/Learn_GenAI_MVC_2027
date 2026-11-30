"""
Session 16 - Part 5, Demo 2 - RAG with LlamaIndex in ~10 lines (Gemini).

LlamaIndex hides loading, chunking, embedding and retrieval behind sensible defaults.
source_nodes tells you which chunks were used - that is how you add citations.

Run:      python 02_rag_llamaindex_gemini.py     (1 request; needs ../session_14_rag_basics/data/docs)
Expected: the answer (24 days), then the source file, page and score of each chunk.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import os, pathlib
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from common.config import GEMINI_MODEL, gemini_client

gemini_client()
DOCS = pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics" / "data" / "docs"
# STEP 1: choose the LLM and the (free, local) embedding model
Settings.llm = GoogleGenAI(model=GEMINI_MODEL, api_key=os.getenv("GEMINI_API_KEY"), temperature=0)
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# STEP 2: load + chunk + embed + index the PDFs in one line
index = VectorStoreIndex.from_documents(SimpleDirectoryReader(str(DOCS)).load_data())
# STEP 3: retrieve the top 4 chunks and answer
resp = index.as_query_engine(similarity_top_k=4).query("How many leave days do employees get?")
print(resp)
for s in resp.source_nodes:
    print(f"- {s.metadata.get('file_name')} p.{s.metadata.get('page_label')} (score {s.score:.2f})")
