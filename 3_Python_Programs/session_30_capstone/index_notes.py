"""
Session 30 - STEP 1: index the course notes so StudyBuddy can search them (RAG, Sessions 13-15).

What happens here:
  1. Read every note file in data/notes/
  2. Split each note into sections at its headings - but NOT at "# comments" inside code blocks
  3. Split long sections into smaller pieces (nothing is thrown away)
  4. Add a short header to each chunk ("Session 6: ... Section: ...") so it makes sense on its own
  5. Store everything in a fresh Chroma vector database
Searching uses HYBRID search: meaning (vectors) + exact words (BM25), merged with RRF (Session 13).

Run:  python index_notes.py          (rebuilds the index from scratch, no API key needed)
"""
import pathlib
import re

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

HERE = pathlib.Path(__file__).resolve().parent
NOTES_DIR = HERE / "data" / "notes"          # filled by 00_copy_course_notes.py
DB_DIR = HERE / "studybuddy_db"
CHUNK_SIZE = 1500                            # characters per chunk (about 375 tokens)
COLLECTION = "course"

embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
db = chromadb.PersistentClient(str(DB_DIR))


# ---------------------------------------------------------------- STEP 2: split into sections
def split_into_sections(text):
    """Split Markdown at '#' and '##' headings, ignoring lines inside ``` code blocks."""
    sections, current, in_code = [], [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code                      # entering or leaving a code block
        is_heading = (not in_code) and re.match(r"#{1,2} ", line)
        if is_heading and current:
            sections.append("\n".join(current))        # close the previous section
            current = []
        current.append(line)
    if current:
        sections.append("\n".join(current))
    return sections


# ---------------------------------------------------------------- STEP 3: split long sections
def split_long_section(section, size=CHUNK_SIZE):
    """Cut a long section into pieces at paragraph breaks, so no text is lost."""
    pieces, current = [], ""
    for paragraph in section.split("\n\n"):
        if current and len(current) + len(paragraph) > size:
            pieces.append(current)
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        pieces.append(current)
    return pieces


def make_chunks():
    """Return a list of chunks: {"id", "text", "session", "title", "section"}."""
    files = sorted(NOTES_DIR.glob("session_*.md"))
    if not files:
        raise SystemExit(f"No notes found in {NOTES_DIR}. Run: python 00_copy_course_notes.py")
    chunks = []
    for path in files:
        number = int(re.search(r"(\d+)", path.name).group(1))
        text = path.read_text(encoding="utf-8")
        title = re.search(r"^title:(.*)$", text, re.M).group(1).strip()
        for s, section in enumerate(split_into_sections(text)):
            if len(section.strip()) < 80:              # skip tiny fragments (e.g. the title lines)
                continue
            heading = section.strip().splitlines()[0].lstrip("# ").strip()
            for p, piece in enumerate(split_long_section(section)):
                chunks.append({
                    "id": f"s{number}-{s}-{p}",
                    # STEP 4: contextual header - the chunk explains where it comes from
                    "text": f"Session {number}: {title}. Section: {heading}\n\n{piece.strip()}",
                    "session": number, "title": title, "section": heading,
                })
    return chunks


# ---------------------------------------------------------------- STEP 5: build a fresh index
def build():
    """Delete the old index and build a new one (so edited notes never leave stale chunks)."""
    _bm25_cache.clear()                                # the keyword index must be rebuilt too
    if COLLECTION in [c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION)
    col = db.create_collection(COLLECTION, embedding_function=embedder, metadata={"hnsw:space": "cosine"})
    chunks = make_chunks()
    for start in range(0, len(chunks), 200):           # add in batches
        batch = chunks[start:start + 200]
        col.add(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                metadatas=[{k: c[k] for k in ("session", "title", "section")} for c in batch])
    print(f"Indexed {len(chunks)} chunks from {len(list(NOTES_DIR.glob('session_*.md')))} note files")
    return col


def get_collection():
    """Open the index, building it the first time."""
    try:
        col = db.get_collection(COLLECTION, embedding_function=embedder)
        if col.count() > 0:
            return col
    except Exception:
        pass
    return build()


# ---------------------------------------------------------------- searching (hybrid)
_bm25_cache = {}


def _keyword_index(col):
    """BM25 keyword index over all chunks (built once, kept in memory)."""
    if "bm25" not in _bm25_cache:
        data = col.get(include=["documents", "metadatas"])
        tokenized = [re.findall(r"\w+", d.lower()) for d in data["documents"]]
        _bm25_cache.update(bm25=BM25Okapi(tokenized), ids=data["ids"],
                           docs=data["documents"], metas=data["metadatas"])
    return _bm25_cache


def search_notes(query, session=None, k=5):
    """Hybrid search. Returns up to k chunks: [{"session", "section", "text"}].

    session: optional session number (1-30) to search only that session.
    """
    col = get_collection()
    where = {"session": int(session)} if session else None

    # A) meaning: vector search
    vec = col.query(query_texts=[query], n_results=20, where=where)
    vector_ranking = vec["ids"][0]

    # B) exact words: BM25 search
    kw = _keyword_index(col)
    scores = kw["bm25"].get_scores(re.findall(r"\w+", query.lower()))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keyword_ranking = [kw["ids"][i] for i in order
                       if not session or kw["metas"][i]["session"] == int(session)][:20]

    # C) merge both rankings with Reciprocal Rank Fusion: score = sum of 1 / (60 + rank)
    fused = {}
    for ranking in (vector_ranking, keyword_ranking):
        for rank, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)
    best = sorted(fused, key=fused.get, reverse=True)[:k]

    by_id = dict(zip(kw["ids"], zip(kw["docs"], kw["metas"])))
    return [{"session": by_id[i][1]["session"], "section": by_id[i][1]["section"], "text": by_id[i][0]}
            for i in best]


if __name__ == "__main__":
    build()
    print("\nQuick test - 'What is classifier-free guidance?':")
    for hit in search_notes("What is classifier-free guidance?", k=3):
        print(f"  Session {hit['session']:2} | {hit['section']}")
