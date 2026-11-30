"""
Session 25 - Creates sample images: data/bill.png (a restaurant bill) and data/chart.png.
Run once: python 00_make_samples.py      (or use your own photos)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from common.config import data_path

d = data_path(__file__, "x").parent; d.mkdir(exist_ok=True)
img = Image.new("RGB", (520, 420), "white"); dr = ImageDraw.Draw(img)
lines = ["   SPICE GARDEN RESTAURANT", "   Banjara Hills, Hyderabad", "-" * 40,
         "2 x Masala Dosa          Rs 240", "1 x Paneer Butter Masala Rs 320", "4 x Butter Naan          Rs 200",
         "2 x Filter Coffee        Rs 120", "-" * 40, "Subtotal                 Rs 880", "GST 5%                   Rs  44",
         "TOTAL                    Rs 924", "", "   Thank you! Visit again"]
for i, l in enumerate(lines):
    dr.text((30, 20 + i * 28), l, fill="black")
img.save(d / "bill.png")

plt.figure(figsize=(6, 4)); plt.plot(["Q1", "Q2", "Q3", "Q4"], [42, 47, 51, 63], marker="o", color="#14213D")
plt.title("Subscribers (thousands)"); plt.savefig(d / "chart.png", dpi=110, bbox_inches="tight")
print("Created data/bill.png and data/chart.png")
