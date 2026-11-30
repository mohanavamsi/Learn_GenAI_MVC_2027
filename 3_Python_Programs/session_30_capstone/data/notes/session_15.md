title: RAG Part 2 - Chunking, Retrieval Quality, Reranking & Evaluation
module: Module 3 - Building Applications

# Session Overview

A basic RAG demo takes an afternoon. A RAG system users trust takes engineering. Today we upgrade the pipeline at every stage: smarter chunking, contextual retrieval, query transformation, hybrid search, reranking, and above all **evaluation**, so improvements are measured rather than guessed.

## Learning Objectives

- Compare chunking strategies: fixed, recursive, semantic, structure-aware
- Handle tables in PDFs so their rows survive chunking and retrieval
- Apply contextual retrieval to make chunks self-explanatory
- Improve queries with rewriting, multi-query and HyDE
- Add reranking with a cross-encoder
- Understand advanced patterns: parent-child retrieval, agentic RAG, GraphRAG
- Evaluate retrieval (recall@k, MRR) and generation (faithfulness, relevance)
- Build a RAG evaluation harness

## Prerequisites

- Session 14 (working RAG app)
- `pip install openai google-genai python-dotenv`, `pip install chromadb sentence-transformers rank_bm25`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Three questions basic RAG gets wrong |
| 05:00 - 15:00 | Chunking & document parsing | Fixed, recursive, semantic, structural; tables in PDFs; contextual retrieval |
| 15:00 - 25:00 | Better retrieval | Query rewriting, multi-query, HyDE, hybrid search |
| 25:00 - 30:00 | Reranking & advanced patterns | Cross-encoders, parent-child, agentic RAG, GraphRAG |
| 30:00 - 37:00 | Evaluation | Retrieval and generation metrics, test sets |
| 37:00 - 52:00 | Hands-on | Table-aware chunking, reranker, evaluation harness |
| 52:00 - 55:00 | Production checklist | Freshness, permissions, monitoring |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 16 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Our Session 14 RAG app worked... mostly. But ask "What was the revenue growth in Q3?" and it retrieves a chunk saying "Revenue grew 12%" with no mention of WHICH company or WHICH quarter. Ask "Compare the 2025 and 2026 leave policies" and it only finds one. Today we fix these failures systematically and, crucially, learn to MEASURE quality.

# Part 2 - Chunking Strategies & Document Parsing (05:00 - 15:00)

| Strategy | How | Pros | Cons |
|---|---|---|---|
| Fixed-size | Every N characters/tokens with overlap | Simple, predictable | Splits sentences and ideas |
| Recursive | Split on paragraphs, then sentences, then words until size fits | Respects natural boundaries; good default | Still ignores topics |
| Structure-aware | Split by document structure: headings, sections, Markdown, HTML, code functions | Chunks are coherent units | Needs parsing per format |
| Semantic | Embed sentences; split where meaning changes sharply | Topic-coherent chunks | Slower, more complex |
| Sentence-window | Index single sentences; return surrounding window | Precise matching, rich context | More chunks to store |

## Chunk size trade-off

- **Small chunks (100-300 tokens):** precise matches, but may lack context.
- **Large chunks (800-1500 tokens):** more context, but diluted embeddings and more tokens sent.
- **Practical approach:** start around 400-800 tokens, then tune using your evaluation set.

## Contextual retrieval

A chunk like "Revenue grew 12% over the previous quarter" is ambiguous on its own. **Contextual retrieval** (published by Anthropic) uses an LLM to prepend a short explanation of where the chunk sits in the document before embedding:

```
Context: This chunk is from ACME Corp's Q3 2026 earnings report, Financial Results section.
Chunk:   Revenue grew 12% over the previous quarter...
```

Anthropic reported that contextual embeddings plus contextual BM25 reduced retrieval failures substantially, and adding reranking reduced them further. With prompt caching (Session 12), the cost of generating context for every chunk stays low because the full document is cached.

## Tables in PDFs: keep the structure

Real documents are full of tables: price lists, policies, specifications. Plain text extraction keeps the
**words** of a table but loses its **structure**: every value lands on its own line. After chunking, a chunk that
says "Rs 1,499 / 500 GB" no longer says which plan or column those numbers belong to, so retrieval finds the
wrong chunk.

| Approach | How | When |
|---|---|---|
| **One row = one chunk** | read the table (`pdfplumber`) and repeat the column names in every row: `Plan: Team \| Price per month: Rs 1,499 \| Storage: 500 GB` | digital PDFs with real tables |
| **Let a multimodal model read the page** | send the PDF (or a page image) and ask for Markdown tables | scanned PDFs, complex layouts, charts |
| **Keep tables whole** | never split a table across chunks; add the table title as context | small tables |

!! Show the plain-text extraction of the price list first ("one value per line"), then ask the class which chunk would answer "What does the Team plan cost?". Nobody can tell, and neither can the model.

# Part 3 - Better Retrieval (15:00 - 25:00)

## Query transformation

| Technique | Idea | Example |
|---|---|---|
| Query rewriting | LLM rewrites a vague/conversational query into a clear search query | "and what about for interns?" becomes "leave policy for interns" (using chat history) |
| Multi-query | Generate several phrasings, retrieve for each, merge results | Catches different vocabulary |
| Decomposition | Split complex questions into sub-questions | "Compare 2025 and 2026 policies" becomes two searches |
| HyDE | Generate a hypothetical answer, embed *that*, search with it | Answers look more like documents than questions do |
| Step-back | Ask a more general question first | "What are the leave types?" before a specific case |

## Hybrid search + metadata filters

From Session 13: combine BM25 and vectors with Reciprocal Rank Fusion, and filter by metadata (date, department, permissions) extracted from the query.

# Part 4 - Reranking & Advanced Patterns (25:00 - 30:00)

## Reranking

Embedding search uses a **bi-encoder**: query and documents are embedded separately, which is fast but approximate. A **cross-encoder reranker** reads the query and each candidate *together*, which is far more accurate but slower.

```
Retrieve top 50 with hybrid search (fast, high recall)
        |
Rerank the 50 with a cross-encoder (accurate)
        |
Send top 5 to the LLM (high precision)
```

Options: open cross-encoders (`BAAI/bge-reranker`, `ms-marco-MiniLM`), API rerankers (Cohere, Voyage), or an LLM scoring relevance.

## Advanced patterns

| Pattern | What it does |
|---|---|
| Parent-child (small-to-big) | Search small chunks for precision; return their larger parent section for context |
| Agentic RAG | The LLM decides when and what to search, may search multiple times, and checks whether results are sufficient (Session 18) |
| GraphRAG | Build a knowledge graph of entities and relations; good for "connect the dots" and summary questions across a corpus |
| Multimodal RAG | Index images, tables and charts (with vision models or page screenshots) |
| Citation verification | A second pass checks that each claim is supported by a cited chunk |

# Part 5 - Evaluation (30:00 - 37:00)

> If you remember one thing from this session: you can't improve RAG by vibes. Build a test set and measure.

## Build a test set

- 30-100 realistic questions with the **expected answer** and the **source chunk(s)** that contain it.
- Include easy, hard, multi-hop, and **unanswerable** questions.
- Sources: real user questions, subject-matter experts, or LLM-generated questions from your documents (then reviewed by a human).

## Retrieval metrics

| Metric | Meaning |
|---|---|
| Recall@k | Fraction of questions where a correct chunk appears in the top k |
| Precision@k | Fraction of the top-k chunks that are relevant |
| MRR (Mean Reciprocal Rank) | Average of 1/rank of the first correct chunk; rewards ranking it high |

## Generation metrics (often scored with an LLM judge)

| Metric | Question it answers |
|---|---|
| Faithfulness / groundedness | Is every claim supported by the retrieved context? |
| Answer relevance | Does the answer address the question? |
| Correctness | Does it match the expected answer? |
| Context relevance | Was the retrieved context useful? |
| Abstention | Does it correctly say "I don't know" for unanswerable questions? |

Frameworks like **Ragas**, **DeepEval** and **TruLens** implement these. Session 27 covers LLM-as-judge in depth.

# Part 6 - Hands-on (37:00 - 52:00)

## Demo 1: Add a reranker

```
# 3_Python_Programs/session_15_rag_advanced/02_rerank.py  (uses the Session 14 index)
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def retrieve_reranked(question, k_initial=20, k_final=5):
    r = col.query(query_texts=[question], n_results=k_initial)
    cands = list(zip(r["documents"][0], r["metadatas"][0]))
    scores = reranker.predict([(question, text) for text, _ in cands])
    ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
    return [(text, meta, float(s)) for s, (text, meta) in ranked[:k_final]]
```

## Demo 2: Query rewriting with chat history

```
# 3_Python_Programs/session_15_rag_advanced/03_query_rewrite_openai.py
# Gemini version: 03_query_rewrite_gemini.py
from common.config import openai_client, OPENAI_MODEL

HISTORY = [{"role": "user", "content": "How many paid leave days do employees get?"},
           {"role": "assistant", "content": "24 days per year [HR_Handbook.pdf p.1]."}]


def rewrite_query(history, question):
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    r = openai_client().responses.create(model=OPENAI_MODEL, max_output_tokens=60, temperature=0, input=(
        f"<conversation>{convo}</conversation>\nFollow-up: {question}\n"
        "Rewrite the follow-up as a standalone search query. Output only the query."))
    return r.output_text.strip()


print(rewrite_query(HISTORY, "and what about sick days?"))
```

## Demo 3: Evaluation harness

```
# 3_Python_Programs/session_15_rag_advanced/04_eval_rag_openai.py
# Gemini version: 04_eval_rag_gemini.py
import json, pathlib, sys
from statistics import mean
from pydantic import BaseModel
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics"))
from rag_index import retrieve, format_context, SYSTEM
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
TESTS = json.loads(data_path(__file__, "rag_tests.json").read_text(encoding="utf-8"))


class Verdict(BaseModel):
    reason: str
    correct: int        # 1 if it matches the expected answer
    faithful: int       # 1 if every claim is supported by the context


def generate(question, hits):
    return client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, temperature=0, input=(
        f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {question}")).output_text


def judge(t, answer, hits):
    return client.responses.parse(model=OPENAI_MODEL, text_format=Verdict, input=(
        f"<question>{t['question']}</question>\n<expected_answer>{t['expected']}</expected_answer>\n"
        f"<context>{format_context(hits)}</context>\n<answer>{answer}</answer>\n"
        "Explain briefly, then score correct (0/1) and faithful (0/1). For unanswerable questions, "
        "an answer that says the info is not available is correct.")).output_parsed


def evaluate(retriever, label, k=4):
    recall, rr, correct, faithful = [], [], [], []
    for t in TESTS:
        hits = retriever(t["question"])[:k]
        if t.get("source"):
            ranks = [i for i, h in enumerate(hits) if h[1]["source"] == t["source"] and h[1]["page"] == t["page"]]
            recall.append(1 if ranks else 0)
            rr.append(1 / (ranks[0] + 1) if ranks else 0)
        v = judge(t, generate(t["question"], hits), hits)
        correct.append(v.correct); faithful.append(v.faithful)
    print(f"{label:10} recall@{k}={mean(recall):.2f}  MRR={mean(rr):.2f}  correct={mean(correct):.2f}  faithful={mean(faithful):.2f}")


evaluate(retrieve, "baseline")
try:
    sys.path.append(str(pathlib.Path(__file__).resolve().parent))
    from importlib import import_module
    evaluate(import_module("02_rerank").retrieve_reranked, "reranked")
except Exception as e:
    print("reranker skipped:", e)
```

!! Show the before/after numbers on screen. A measured jump like recall@5 from 0.70 to 0.88 is the most convincing moment of the session.

## Demo: table-aware chunking

```
# 3_Python_Programs/session_15_rag_advanced/05_pdf_tables_openai.py  (the key part; Gemini: 05_pdf_tables_gemini.py)
text = PdfReader(PDF).pages[0].extract_text()
plain_chunks = [text[i:i + 120] for i in range(0, len(text), 120)]           # the usual way
with pdfplumber.open(PDF) as pdf:
    header, *rows = pdf.pages[0].extract_tables()[0]
row_chunks = [" | ".join(f"{h}: {v}" for h, v in zip(header, row)) for row in rows]   # one row = one chunk
```

What happens (tested):

| Chunks | Retrieved for "How much storage does the Team plan include and what is its monthly price?" | Answer |
|---|---|---|
| Plain, 4 chunks | the page title and the column names, with no values | "I can't tell." |
| One per row, 3 chunks | `Plan: Team \| Price per month: Rs 1,499 \| Storage: 500 GB \| ...` | "500 GB, Rs 1,499 per month" |

The program ends by sending the PDF to the model and asking for Markdown tables: the multimodal route for scanned
or messy documents.

# Part 7 - Production Checklist (52:00 - 55:00)

- **Freshness:** re-index on document changes (incremental updates, not full rebuilds).
- **Permissions:** filter retrieval by the user's access rights; never leak restricted chunks.
- **Document parsing:** use quality parsers for tables, scanned PDFs (OCR), slides.
- **Monitoring:** log queries, retrieved chunk IDs, answers, latency, user feedback.
- **Fallbacks:** when retrieval confidence is low, say so or escalate to a human.
- **Cost:** cache contexts, limit top-k, use small models for rewriting and judging.

# Part 8 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Chunking quality drives retrieval quality; respect document structure.
- Contextual retrieval makes each chunk self-explanatory.
- Query rewriting fixes conversational and vague questions.
- Retrieve broadly, rerank precisely, send a few strong chunks.
- Measure retrieval (recall@k, MRR) and generation (faithfulness, correctness) on a test set.

## Quiz

1. Why might small chunks hurt answer quality?
2. What problem does contextual retrieval solve?
3. Why is a cross-encoder more accurate than a bi-encoder?
4. What does recall@5 measure?
5. Why include unanswerable questions in your test set?

### Answers

1. They may lack surrounding context needed to understand or answer.
2. Chunks lose meaning when separated from their document; adding context improves embeddings and search.
3. It processes query and document together, modeling their interaction directly.
4. The fraction of questions whose correct source appears in the top 5 retrieved chunks.
5. To check that the system abstains instead of hallucinating.

## Homework

1. Create a 30-question test set for your Session 14 RAG app.
2. Measure baseline, then add reranking and hybrid search; record the metric changes.
3. Try two chunk sizes and pick the best by recall@5.

## Next session

> Session 16: frameworks. LangChain, LlamaIndex and friends: what they give you, what they cost you in complexity, and when plain Python is better. See you on MVC!
