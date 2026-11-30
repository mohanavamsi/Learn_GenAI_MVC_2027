"""
Mini Project 2 - Company Policy Q&A (RAG with citations) (intermediate)

Ask questions about company policies and get answers that quote their source - or an honest
"I couldn't find that". This is the most common GenAI app in companies.
What it shows (the full RAG pipeline from Sessions 13-15):
  INDEX:  load documents -> split into chunks at headings -> embed (free, local model) -> keep the vectors
  QUERY:  embed the question -> find the closest chunks -> grounded prompt -> answer with [source] citations
Plus: upload your own PDF/TXT/MD files, see exactly which chunks the model read, and tune how many it gets.

Run (from this folder):   streamlit run app.py      (first run downloads a small ~90 MB embedding model)
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
import io
import re
import numpy as np
import streamlit as st
from llm import PROVIDERS, ask, friendly_error, model_name

HERE = pathlib.Path(__file__).parent
SYSTEM = ("You answer employee questions using ONLY the documents provided. After each fact, cite its source like "
          "[HR_Leave_Policy.md > Sick leave]. If the documents don't contain the answer, say exactly: "
          "\"I couldn't find that in the policies.\" Never guess.")

st.set_page_config(page_title="Policy Q&A", page_icon="📚")
st.title("📚 Company Policy Q&A")
st.caption("Retrieval-Augmented Generation: answers come from the documents, with citations.")


# ---------- STEP 1: load documents (samples + uploads) ----------
def read_file(name, data):
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


# ---------- STEP 2: chunk - split at headings, so each chunk is one topic with its own title ----------
def chunk(name, text, max_chars=900):
    chunks, title = [], "Introduction"
    for block in re.split(r"\n(?=#+ )", text):                     # a new chunk at every Markdown heading
        lines = block.strip().splitlines()
        if not lines:
            continue
        if lines[0].startswith("#"):
            title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
        else:
            body = block.strip()
        for i in range(0, len(body), max_chars):                    # very long sections: split further
            if body[i:i + max_chars].strip():
                chunks.append({"source": name, "section": title, "text": body[i:i + max_chars]})
    return chunks


@st.cache_resource                       # load the embedding model once, not on every click
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner="Indexing documents...")
def build_index(files):                  # files = tuple of (name, bytes) so Streamlit can cache it
    chunks = [c for name, data in files for c in chunk(name, read_file(name, data))]
    # STEP 3: embed each chunk WITH its source and section, so the vector knows the context
    vectors = embedder().encode([f"{c['source']} - {c['section']}: {c['text']}" for c in chunks],
                                normalize_embeddings=True)
    return chunks, vectors


with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    top_k = st.slider("Chunks given to the model (top-k)", 1, 8, 4)
    st.caption(f"Model: `{model_name(provider)}`")
    uploads = st.file_uploader("Add your own documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    use_samples = st.checkbox("Include the sample policies", value=True)

files = []
if use_samples:
    files += [(p.name, p.read_bytes()) for p in sorted((HERE / "sample_docs").glob("*.md"))]
files += [(u.name, u.getvalue()) for u in uploads or []]
if not files:
    st.info("Add a document or tick 'Include the sample policies'.")
    st.stop()
chunks, vectors = build_index(tuple(files))
st.sidebar.success(f"{len(files)} documents, {len(chunks)} chunks indexed")


# ---------- STEP 4: retrieve - the closest chunks by meaning ----------
def retrieve(question, k):
    scores = vectors @ embedder().encode(question, normalize_embeddings=True)   # cosine similarity (Session 13)
    best = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in best]


examples = ["How many sick days do I get?", "Can I use ChatGPT with customer data?",
            "What is the hotel limit in Mumbai?", "What is the CEO's salary?"]
st.write("Try:", " · ".join(f"*{e}*" for e in examples))

if question := st.chat_input("Ask about leave, IT, travel..."):
    st.chat_message("user").markdown(question)
    hits = retrieve(question, top_k)
    # STEP 5: a grounded prompt - documents first, in tags, then the question (Session 14)
    context = "\n\n".join(f'<document source="{c["source"]} > {c["section"]}">\n{c["text"]}\n</document>' for c, _ in hits)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the policies..."):
                answer = ask(provider, f"<documents>\n{context}\n</documents>\n\nQuestion: {question}", system=SYSTEM)
            st.markdown(answer)
        except (Exception, SystemExit) as e:
            st.error(friendly_error(e))
        # STEP 6: show what the model read - the most useful debugging habit in RAG
        with st.expander(f"🔎 The {len(hits)} chunks the model read"):
            for c, score in hits:
                st.markdown(f"**{c['source']} > {c['section']}**  (similarity {score:.2f})")
                st.text(c["text"][:500])
