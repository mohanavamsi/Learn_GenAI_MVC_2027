title: RAG Part 1 - Retrieval-Augmented Generation Architecture & Basic Pipeline
module: Module 3 - Building Applications

# Session Overview

LLMs don't know your company's documents, last week's news, or your personal notes, and they sometimes make things up. **Retrieval-Augmented Generation (RAG)** fixes this by retrieving relevant information and giving it to the model at query time. RAG is the most widely deployed GenAI pattern in industry. Today we understand the architecture and build a complete document Q&A system with citations.

## Learning Objectives

- Explain what RAG is and why it's needed
- Describe the two RAG pipelines: indexing and querying
- Load and chunk documents (PDFs, text)
- Build a retrieval step with a vector database
- Write grounded prompts that use retrieved context and cite sources
- Build an end-to-end "chat with your PDFs" app
- Compare RAG with fine-tuning and long context

## Prerequisites

- Sessions 9, 12, 13
- `pip install openai google-genai python-dotenv`, `pip install chromadb sentence-transformers pypdf`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | LLM hallucinates a company policy; RAG answers correctly |
| 05:00 - 15:00 | Why RAG | Knowledge cutoff, private data, hallucinations |
| 15:00 - 27:00 | Architecture | Indexing and query pipelines, components |
| 27:00 - 33:00 | The grounded prompt | Context formatting, citations, "I don't know" |
| 33:00 - 50:00 | Hands-on | Chat with your PDFs, end to end |
| 50:00 - 55:00 | RAG vs alternatives | Fine-tuning, long context; failure points |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 15 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! I asked a chatbot: "What's the leave policy at my company?" It confidently invented one: "You get 20 days." Wrong! It has never seen my company's documents. Now watch the same question with RAG: "According to the HR Handbook section 4.2, you get 24 days of paid leave." Correct, and with a citation. Today, we build that.

# Part 2 - Why RAG? (05:00 - 15:00)

| Problem with plain LLMs | How RAG helps |
|---|---|
| Knowledge cutoff | Retrieve up-to-date documents at query time |
| No access to private data | Index your own documents; no retraining needed |
| Hallucinations | Ground answers in real sources; ask the model to answer only from context |
| No citations | Return source chunks so users can verify |
| Updating knowledge is expensive | Just update the index; no retraining |
| Access control | Retrieve only documents the user is allowed to see |

> Analogy: a plain LLM is a student taking a closed-book exam from memory. RAG turns it into an open-book exam. The student still needs to be smart, but now they can look up the facts.

# Part 3 - The Architecture (15:00 - 27:00)

## Pipeline 1: Indexing (offline, once or periodically)

```
Documents (PDF, HTML, DOCX, DB)
      |
   [Load & extract text]
      |
   [Clean]  (remove headers, footers, boilerplate)
      |
   [Chunk]  (split into ~300-800 token pieces with overlap)
      |
   [Embed]  (embedding model -> vector per chunk)
      |
   [Store]  (vector DB: vector + text + metadata like source, page)
```

## Pipeline 2: Querying (online, every question)

```
User question
      |
   [Embed question]  (same embedding model)
      |
   [Retrieve top-k chunks]  (vector / hybrid search + metadata filters)
      |
   [Build prompt]  (instructions + retrieved chunks + question)
      |
   [LLM generates answer with citations]
      |
   Answer + sources shown to user
```

## Key design choices

| Choice | Starting point |
|---|---|
| Chunk size | 300-800 tokens; overlap 10-20% |
| Embedding model | A strong general model; test multilingual if needed |
| Top-k | 3-8 chunks |
| LLM | Balanced tier model; temperature low (0-0.3) |
| Metadata | Source file, page, section, date, access permissions |

# Part 4 - The Grounded Prompt (27:00 - 33:00)

```
system:
You are the company's HR assistant. Answer using ONLY the information in the
<documents>. If the documents don't contain the answer, say you don't know and
suggest contacting HR. Cite sources as [source, page] after each claim.

user:
<documents>
<document id="1" source="HR_Handbook.pdf" page="12">
Full-time employees receive 24 days of paid leave per calendar year...
</document>
<document id="2" source="HR_Handbook.pdf" page="13">
Unused leave of up to 10 days may be carried forward...
</document>
</documents>

Question: How many leave days do I get and can I carry them over?
```

## Prompt principles for RAG

- **Restrict to context:** "Answer using only the documents."
- **Permit "I don't know":** this prevents the model filling gaps with guesses.
- **Require citations** with source and page.
- **Documents first, question last** (Session 12).
- **Quote then answer:** for complex questions, ask the model to extract relevant quotes first.

# Part 5 - Hands-on: Chat with Your PDFs (33:00 - 50:00)

```
# 3_Python_Programs/session_14_rag_basics/rag_index.py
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

# 3_Python_Programs/session_14_rag_basics/01_rag_app_openai.py
# Gemini version: 01_rag_app_gemini.py
from common.config import openai_client, OPENAI_MODEL
from rag_index import retrieve, format_context, SYSTEM

client = openai_client()


def answer(question):
    hits = retrieve(question)                                        # 1. retrieve
    prompt = f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {question}"   # 2. docs first
    r = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=prompt,
                                temperature=0, max_output_tokens=600)            # 3. grounded answer
    return r.output_text, hits


while (q := input("\nAsk your documents (blank to quit): ").strip()):
    text, hits = answer(q)
    print("\n" + text)
    print("\nRetrieved:", [(m["source"], m["page"], round(d, 3)) for _, m, d in hits])
```

## Demo script for the video

1. Put 2-3 PDFs in a `docs/` folder (a company handbook, a product manual, a research paper).
2. Run the app: it indexes once, then answers questions.
3. Ask an answerable question and show the citations.
4. Ask something NOT in the documents; show the model saying it couldn't find it.
5. Print the retrieved chunks to show what the model actually saw. This is the most important debugging habit in RAG.

!! Turn this into a web UI with about 15 lines of Streamlit (st.chat_input, st.chat_message). We'll do proper deployment in Session 29, but a quick UI makes the demo far more impressive.

# Part 6 - RAG vs Alternatives & Failure Points (50:00 - 55:00)

| Approach | Best for | Weakness |
|---|---|---|
| RAG | Large, changing, private knowledge; citations needed | Retrieval can miss; more moving parts |
| Long context (stuff everything) | A few documents, one-off analysis | Cost per query; context limits |
| Fine-tuning | Teaching style, format, behavior | Poor at adding facts; expensive to update |
| RAG + fine-tuning | Domain style plus fresh knowledge | Most complex |

## Where basic RAG fails (fixed in Session 15)

1. **Bad chunking** splits answers across chunks or mixes topics.
2. **Retrieval misses:** the right chunk isn't in the top-k.
3. **Vocabulary mismatch** between question and document.
4. **Multi-hop questions** need information from several documents.
5. **Tables and images** in PDFs get extracted poorly.
6. **No evaluation:** you can't improve what you don't measure.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- RAG = retrieve relevant context, then generate a grounded answer.
- Two pipelines: indexing (load, chunk, embed, store) and querying (embed, retrieve, prompt, generate).
- Grounded prompts restrict answers to context, allow "I don't know", and cite sources.
- Always inspect retrieved chunks when debugging.
- RAG adds knowledge; fine-tuning shapes behavior.

## Quiz

1. Name three problems RAG solves.
2. What are the steps of the indexing pipeline?
3. Why tell the model it may say "I don't know"?
4. Why use chunk overlap?
5. When would you choose fine-tuning over RAG?

### Answers

1. Any three: knowledge cutoff, private data access, hallucinations, citations, cheap updates, access control.
2. Load, clean, chunk, embed, store.
3. It reduces hallucinations by giving the model an acceptable alternative to guessing.
4. So information near chunk boundaries isn't cut off and lost from both chunks.
5. When you need to change behavior, style or format rather than add knowledge.

## Homework

1. Build `01_rag_app_openai.py (or _gemini)` with 3 of your own PDFs. Ask 10 questions and note which fail.
2. For each failure, check the retrieved chunks: was it a retrieval problem or a generation problem?
3. Add a simple Streamlit chat interface.

## Next session

> Session 15: RAG Part 2, making it production-grade. Smarter chunking, query rewriting, hybrid retrieval, reranking, contextual retrieval, and how to evaluate RAG quality with real metrics. See you on MVC!
