title: Embeddings & Vector Databases
module: Module 3 - Building Applications

# Session Overview

Welcome to Module 3, where we start building real GenAI applications. The first building block is **semantic search**: finding information by meaning instead of keywords. That needs two things: **embeddings** to turn text into meaning-vectors, and **vector databases** to search millions of those vectors in milliseconds. Today we build a semantic search engine from scratch, then with ChromaDB.

## Learning Objectives

- Explain embedding models and how they differ from generative LLMs
- Choose an embedding model (dimensions, languages, cost, open vs API)
- Compute similarity: cosine, dot product, Euclidean distance
- Understand how approximate nearest neighbor (ANN) indexes like HNSW work
- Compare vector databases: Chroma, FAISS, pgvector, Qdrant, Pinecone, Weaviate
- Use metadata filtering and hybrid search (keyword + vector)
- Build a semantic search app

## Prerequisites

- Sessions 2 and 4
- `pip install sentence-transformers chromadb numpy faiss-cpu rank_bm25`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Keyword search fails; semantic search succeeds |
| 05:00 - 15:00 | Embedding models | What they are, how they're trained, how to choose |
| 15:00 - 23:00 | Similarity & search | Distance metrics, brute force vs ANN |
| 23:00 - 33:00 | Vector databases | HNSW, features, comparison, metadata, hybrid search |
| 33:00 - 50:00 | Hands-on | NumPy search, ChromaDB app, hybrid search |
| 50:00 - 55:00 | Use cases & pitfalls | Recommendations, dedup, clustering; common mistakes |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 14 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome to Module 3 on MVC! Imagine searching a company help center for "my laptop won't turn on". Keyword search looks for those exact words and finds nothing, because the article is titled "Troubleshooting power issues". Semantic search understands the MEANING and finds it instantly. That's the power of embeddings, and today we build it ourselves.

# Part 2 - Embedding Models (05:00 - 15:00)

An **embedding model** maps text (or images, audio) to a fixed-length vector so that **similar meanings are close together**.

| | Generative LLM | Embedding model |
|---|---|---|
| Output | Text, token by token | One vector (e.g. 384-3072 numbers) |
| Purpose | Create content | Represent meaning for search, clustering, classification |
| Cost | Higher | Very cheap and fast |
| Architecture | Decoder | Usually encoder (BERT-like), pooled into one vector |

## How they're trained: contrastive learning

The model sees pairs that should be similar (a question and its answer, a title and its article) and pairs that shouldn't. Training pulls similar pairs together and pushes dissimilar pairs apart in vector space.

## Choosing an embedding model

| Factor | Consider |
|---|---|
| Quality | Check the MTEB leaderboard (Massive Text Embedding Benchmark), especially the retrieval tasks, and test on your data |
| Dimensions | More dimensions = more nuance but more storage; 384-1536 is common |
| Languages | Multilingual models for Indian languages and mixed content |
| Max input length | 512 tokens for many small models; 8K+ for newer ones |
| Hosting | Open (sentence-transformers, BGE, E5, Nomic) vs API (Voyage AI, OpenAI, Cohere, Google) |
| Domain | Specialized models exist for code, law, finance, medicine |

!! Critical rule: you must embed your documents AND your queries with the SAME embedding model. Vectors from different models live in different spaces and can't be compared.

# Part 3 - Similarity & Search (15:00 - 23:00)

| Metric | Formula intuition | Notes |
|---|---|---|
| Cosine similarity | Angle between vectors | Most common for text; ignores length |
| Dot product | Angle and length | Equal to cosine when vectors are normalized |
| Euclidean (L2) distance | Straight-line distance | Smaller = more similar |

## Brute force vs approximate search

- **Brute force (exact):** compare the query with every vector. Perfect accuracy; fine up to roughly 100K vectors.
- **Approximate nearest neighbor (ANN):** use a clever index to check only a small fraction of vectors. Slightly less accurate, but milliseconds over billions of vectors.

# Part 4 - Vector Databases (23:00 - 33:00)

## How HNSW works (the most popular index)

**Hierarchical Navigable Small World** graphs: vectors are nodes connected to their neighbors in multiple layers. The top layer has few nodes with long-range links (like highways), lower layers have more nodes with short links (like local streets). Search starts at the top, greedily moves toward the query, then descends layers to refine.

> It's like finding a house in a new city: take the highway to the right district, then main roads to the neighborhood, then local streets to the exact address.

Other index types: **IVF** (cluster vectors, search only nearby clusters), **PQ** (product quantization compresses vectors to save memory).

## What a vector database adds beyond an index

- Storage and persistence of vectors + the original text + **metadata**
- CRUD operations: insert, update, delete
- **Metadata filtering:** "only documents from 2026 in the HR category"
- Scaling, replication, access control
- Hybrid search (vectors + keywords)

## Comparison

| Option | Type | Best for |
|---|---|---|
| NumPy / scikit-learn | In-memory arrays | Learning, small datasets |
| FAISS (Meta) | Library | High-performance local search, research |
| Chroma | Embedded / lightweight DB | Prototypes, local apps, tutorials |
| pgvector | PostgreSQL extension | Teams already on Postgres; vectors next to relational data |
| Qdrant, Weaviate, Milvus | Open-source vector DBs | Production self-hosted or managed |
| Pinecone | Fully managed service | Production without ops work |
| Elasticsearch / OpenSearch | Search engines with vector support | Combining mature keyword search with vectors |

## Hybrid search

Vectors capture meaning but can miss **exact terms**: product codes like "XR-2291", names, acronyms. Keyword search (BM25) catches those. **Hybrid search** runs both and merges results, often with **Reciprocal Rank Fusion (RRF)**: each result's score is the sum of 1/(k + rank) across both lists.

# Part 5 - Hands-on (33:00 - 50:00)

## Demo 1: Semantic search with NumPy

```
# Simplified from 3_Python_Programs/session_13_embeddings_vector_db/01_numpy_search.py
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
docs = [
    "Troubleshooting power issues: if your laptop does not start, check the charger.",
    "How to reset your account password from the login page.",
    "Our refund policy allows returns within 30 days of purchase.",
    "Connecting to Wi-Fi: open settings and select your network.",
    "Battery care: avoid keeping the device at 100% charge all the time.",
]
doc_vecs = model.encode(docs, normalize_embeddings=True)

def search(query, k=2):
    q = model.encode([query], normalize_embeddings=True)[0]
    scores = doc_vecs @ q                       # cosine similarity (normalized vectors)
    top = np.argsort(-scores)[:k]
    return [(round(float(scores[i]), 3), docs[i]) for i in top]

for q in ["my laptop won't turn on", "I want my money back", "internet not working"]:
    print(q, "->", search(q))
```

## Demo 2: A persistent ChromaDB knowledge base with metadata

```
# Simplified from 3_Python_Programs/session_13_embeddings_vector_db/02_chroma_knowledge_base.py
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./kb")
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
col = client.get_or_create_collection("helpdesk", embedding_function=ef,
                                      metadata={"hnsw:space": "cosine"})

col.upsert(
    ids=["d1", "d2", "d3", "d4"],
    documents=[
        "Employees get 24 days of paid leave per year.",
        "Laptops are refreshed every 3 years by the IT team.",
        "Expense claims must be submitted within 30 days.",
        "VPN is required when accessing internal tools remotely.",
    ],
    metadatas=[{"dept": "HR"}, {"dept": "IT"}, {"dept": "Finance"}, {"dept": "IT"}],
)

res = col.query(query_texts=["how many holidays do I get?"], n_results=2)
print(res["documents"], res["distances"])

res = col.query(query_texts=["working from home security"], n_results=2, where={"dept": "IT"})
print(res["documents"])
```

## Demo 3: Hybrid search with BM25 + vectors + RRF

```
# Simplified from 3_Python_Programs/session_13_embeddings_vector_db/03_hybrid_search.py
from rank_bm25 import BM25Okapi
import numpy as np

bm25 = BM25Okapi([d.lower().split() for d in docs])

def hybrid(query, k=3, c=60):
    kw_rank = np.argsort(-bm25.get_scores(query.lower().split()))
    q = model.encode([query], normalize_embeddings=True)[0]
    vec_rank = np.argsort(-(doc_vecs @ q))
    scores = {}
    for ranking in (kw_rank, vec_rank):
        for r, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0) + 1 / (c + r + 1)
    return [docs[i] for i in sorted(scores, key=scores.get, reverse=True)[:k]]

print(hybrid("refund within 30 days"))
```

!! Visual idea: reduce embeddings to 2D with UMAP or PCA and plot them. Clusters of related documents appear on screen and make "meaning as geometry" tangible.

# Part 6 - Use Cases & Pitfalls (50:00 - 55:00)

## Use cases beyond RAG

- **Recommendations:** "users who liked this article" via nearest neighbors
- **Deduplication:** find near-duplicate tickets, products or documents
- **Clustering & topic discovery:** group customer feedback by theme
- **Classification:** nearest labeled examples, or embeddings as features for a small classifier
- **Anomaly detection:** items far from all clusters

## Pitfalls

| Pitfall | Fix |
|---|---|
| Mixing embedding models | Re-embed everything when changing models; store model name in metadata |
| Embedding huge documents as one vector | Chunk them (Session 15) |
| Ignoring exact-match needs | Use hybrid search |
| No metadata | Store source, date, author, permissions for filtering and citations |
| Exceeding model's max input length | Text gets silently truncated; chunk appropriately |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Embedding models turn content into meaning-vectors; similar meaning = close vectors.
- Use the same model for documents and queries.
- ANN indexes like HNSW make search fast at scale.
- Vector databases add storage, metadata filtering and scaling.
- Hybrid search combines semantic and keyword strengths.

## Quiz

1. How is an embedding model different from a generative LLM?
2. When are cosine similarity and dot product the same?
3. What does HNSW trade for speed?
4. Why is hybrid search useful?
5. What happens if you embed queries with a different model than documents?

### Answers

1. It outputs a single vector representing meaning instead of generating text.
2. When vectors are normalized to unit length.
3. A small amount of accuracy (approximate results).
4. It catches exact terms such as codes and names that vector search can miss, while keeping semantic matching.
5. Results become meaningless, because the vectors live in different spaces.

## Homework

1. Build a semantic search over 50+ of your own notes or FAQ entries with Chroma.
2. Try two embedding models and compare top-3 results for 10 queries.
3. Add metadata filters (category, date) to your search.

## Next session

> Session 14: RAG, Retrieval-Augmented Generation. We connect today's vector search to an LLM so it can answer questions about YOUR documents, with citations. See you on MVC!
