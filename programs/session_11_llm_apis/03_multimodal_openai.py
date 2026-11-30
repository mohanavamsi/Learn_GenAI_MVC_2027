"""
Session 11 - Part 4 - Send an image and a PDF to the model (OpenAI).
First run 00_make_sample_data.py to create data/sales_chart.png and data/report.pdf.

Run: python 03_multimodal_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import base64
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()
b64 = lambda p: base64.standard_b64encode(p.read_bytes()).decode()

# 1. image: sent as a data URL inside an input_image part
img = data_path(__file__, "sales_chart.png")
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    {"type": "input_text", "text": "What trend does this chart show? Give 3 insights."},
    {"type": "input_image", "image_url": f"data:image/png;base64,{b64(img)}"},
]}])
print("CHART:\n", r.output_text)

# 2. PDF: sent as an input_file part
pdf = data_path(__file__, "report.pdf")
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    {"type": "input_file", "filename": "report.pdf", "file_data": f"data:application/pdf;base64,{b64(pdf)}"},
    {"type": "input_text", "text": "Summarize the key financial figures and the 2027 plans."},
]}])
print("\nPDF:\n", r.output_text, f"\n(input tokens: {r.usage.input_tokens} - files cost tokens too)")
