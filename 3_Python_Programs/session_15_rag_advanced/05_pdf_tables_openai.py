"""
Session 15 - Part 3 - Tables in PDFs: why RAG gets them wrong, and how to fix it (OpenAI).

Plain text extraction keeps the WORDS of a table but loses its STRUCTURE: every value lands on its own
line. Split that into chunks and a chunk like "Rs 1,499 / 500 GB" no longer says which plan or column
the numbers belong to - so retrieval finds the wrong chunk and the model can't answer.
The fix: turn each table ROW into a self-contained chunk that repeats the column names.

  STEP 1  make a sample price list PDF with a table (data/price_list.pdf)
  STEP 2  plain text -> fixed-size chunks (the usual way)          -> retrieval misses
  STEP 3  pdfplumber reads the table -> one chunk per row + headers -> retrieval hits
  STEP 4  ask the model with each retrieved chunk and compare the answers
  STEP 5  bonus: let the model read the PDF itself and write the table as Markdown

Run:      python 05_pdf_tables_openai.py      (needs: pip install pdfplumber)
Expected: plain chunks -> "can't tell" or a wrong answer; row chunks -> "500 GB, Rs 1,499 per month".
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import base64
import pdfplumber
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from common.config import openai_client, OPENAI_MODEL, data_path

PDF = data_path(__file__, "price_list.pdf")
QUESTION = "How much storage does the Team plan include and what is its monthly price?"


# ---------- STEP 1: a realistic PDF with a table ----------
def make_pdf():
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    st = getSampleStyleSheet()
    cell = st["BodyText"]; cell.fontSize = 9; cell.leading = 11
    rows = [["Plan", "Price per month", "Storage", "Includes"],
            ["Starter", "Rs 299", "50 GB", Paragraph("1 user, email support, basic analytics dashboard", cell)],
            ["Team", "Rs 1,499", "500 GB", Paragraph("Up to 10 users, priority chat support, shared workspaces, admin roles", cell)],
            ["Business", "Rs 4,999", "2 TB", Paragraph("Unlimited users, 24x7 phone support, SSO and audit logs, custom contracts", cell)]]
    table = Table(rows, colWidths=[70, 90, 60, 240])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    PDF.parent.mkdir(exist_ok=True)
    SimpleDocTemplate(str(PDF), pagesize=A4).build([
        Paragraph("MVC Cloud - Price List 2027", st["Title"]),
        Paragraph("All prices exclude 18% GST. Annual plans get 2 months free.", st["BodyText"]), Spacer(1, 12), table])


if not PDF.exists():
    make_pdf()
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def top_chunk(chunks):
    """Plain semantic retrieval (Session 13): the chunk closest in meaning to the question."""
    scores = embedder.encode(chunks, normalize_embeddings=True) @ embedder.encode(QUESTION, normalize_embeddings=True)
    return chunks[int(scores.argmax())]


# ---------- STEP 2: the usual way - plain text, fixed-size chunks ----------
text = PdfReader(PDF).pages[0].extract_text()
plain_chunks = [text[i:i + 120] for i in range(0, len(text), 120)]
print("PLAIN TEXT (structure lost - one value per line):\n" + text[:260] + "...\n")
plain_hit = top_chunk(plain_chunks)
print(f"Plain chunks: {len(plain_chunks)}. Retrieved:\n  {plain_hit!r}\n")

# ---------- STEP 3: table-aware chunking - one row = one self-contained chunk ----------
with pdfplumber.open(PDF) as pdf:
    header, *rows = pdf.pages[0].extract_tables()[0]
row_chunks = [" | ".join(f"{h}: {' '.join((v or '').split())}" for h, v in zip(header, row)) for row in rows]
row_hit = top_chunk(row_chunks)
print(f"Row chunks: {len(row_chunks)}. Retrieved:\n  {row_hit!r}\n")


# ---------- STEP 4: the same question, answered from each retrieved chunk ----------
def answer(context):
    r = openai_client().responses.create(
        model=OPENAI_MODEL, input=f"<context>{context}</context>\nQuestion: {QUESTION}", temperature=0,
        instructions="Answer only from the context. If it's not there, say you can't tell.", max_output_tokens=150)
    return (r.output_text or "").strip()


print("ANSWER from the plain chunk:", answer(plain_hit))
print("ANSWER from the row chunk:  ", answer(row_hit))

# ---------- STEP 5 (bonus): let a multimodal model read the PDF and rebuild the table ----------
b64 = base64.standard_b64encode(PDF.read_bytes()).decode()
r = openai_client().responses.create(model=OPENAI_MODEL, max_output_tokens=600, input=[{"role": "user", "content": [
    {"type": "input_file", "filename": "price_list.pdf", "file_data": f"data:application/pdf;base64,{b64}"},
    {"type": "input_text", "text": "Convert every table in this PDF to a Markdown table. Output only the tables."}]}])
print("\nThe model read the PDF and rebuilt the table (useful for scanned or complex PDFs):\n" + (r.output_text or ""))
