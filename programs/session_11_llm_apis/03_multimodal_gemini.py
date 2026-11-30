"""
Session 11 - Part 4 - Send an image and a PDF to the model (Gemini).

Modern models read images and PDFs directly. A file becomes a "Part" (bytes + MIME type)
that goes into the contents list next to your text question.

Run:      python 00_make_sample_data.py   (once)   then   python 03_multimodal_gemini.py   (2 requests)
Expected: 3 insights about the sales chart, then a summary of the PDF and its token cost.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

client = gemini_client()

# STEP 1: an image - bytes + MIME type, then the question
img = types.Part.from_bytes(data=data_path(__file__, "sales_chart.png").read_bytes(), mime_type="image/png")
r = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(),
                                   contents=[img, "What trend does this chart show? Give 3 insights."])
print("CHART:\n", r.text)

# STEP 2: a PDF works the same way (every page costs input tokens)
pdf = types.Part.from_bytes(data=data_path(__file__, "report.pdf").read_bytes(), mime_type="application/pdf")
r = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(),
                                   contents=[pdf, "Summarize the key financial figures and the 2027 plans."])
print("\nPDF:\n", r.text, f"\n(input tokens: {r.usage_metadata.prompt_token_count} - files cost tokens too)")
