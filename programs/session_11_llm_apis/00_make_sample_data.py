"""
Session 11 - Creates sample files used by the multimodal demos:
   data/sales_chart.png   (a bar chart)
   data/report.pdf        (a 2-page PDF)
Run once: python 00_make_sample_data.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from common.config import data_path

out = data_path(__file__, "x").parent
out.mkdir(exist_ok=True)

months = ["Jul", "Aug", "Sep", "Oct", "Nov"]
sales = [120, 135, 90, 160, 210]
plt.figure(figsize=(6, 4))
plt.bar(months, sales, color="#1B7F79")
plt.title("MVC course sales (units)")
plt.ylabel("Units sold")
plt.savefig(out / "sales_chart.png", dpi=120, bbox_inches="tight")

c = canvas.Canvas(str(out / "report.pdf"), pagesize=A4)
c.setFont("Helvetica-Bold", 16); c.drawString(72, 780, "MVC Learning - Annual Report 2026")
c.setFont("Helvetica", 11)
for i, line in enumerate(["Revenue: Rs 2.4 crore (up 38% from 2025).", "Operating cost: Rs 1.5 crore.",
                          "Subscribers: 51,500. Top course: Learning Generative AI in 30 Sessions.",
                          "Key risk: video hosting costs rising 31% year on year."]):
    c.drawString(72, 740 - i * 20, line)
c.showPage(); c.setFont("Helvetica", 11)
c.drawString(72, 780, "Page 2 - Plans for 2027: Telugu and Hindi course versions, mobile app relaunch.")
c.save()
print("Created", out / "sales_chart.png", "and", out / "report.pdf")
