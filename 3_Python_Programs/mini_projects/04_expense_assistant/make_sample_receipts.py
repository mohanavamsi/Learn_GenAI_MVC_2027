"""Create 3 sample receipt images in sample_receipts/ so you can try the app without real receipts.
Run once:  python make_sample_receipts.py     (or photograph your own receipts)"""
import pathlib
from PIL import Image, ImageDraw

OUT = pathlib.Path(__file__).with_name("sample_receipts")
OUT.mkdir(exist_ok=True)

RECEIPTS = {
    "cafe.png": ["   BREW & BEANS CAFE", "   Jubilee Hills, Hyderabad", "   Date: 12-11-2026", "-" * 34,
                 "Cappuccino x2         Rs 360", "Veg sandwich x1       Rs 220", "Brownie x1            Rs 140",
                 "-" * 34, "Subtotal              Rs 720", "GST 5%                Rs  36", "TOTAL                 Rs 756",
                 "", "   Paid by UPI. Thank you!"],
    "taxi.png": ["   QUICKRIDE CABS", "   Trip receipt", "   Date: 14-11-2026", "-" * 34,
                 "Pickup: Hitech City", "Drop:   RGI Airport", "Distance: 32 km", "-" * 34,
                 "Fare                  Rs 812", "Toll                  Rs  60", "TOTAL                 Rs 872"],
    "books.png": ["   PAGE TURNER BOOKS", "   Abids, Hyderabad", "   Date: 18-11-2026", "-" * 34,
                  "Hands-On LLMs x1      Rs 1,450", "Python Crash Course   Rs   899", "-" * 34,
                  "TOTAL                 Rs 2,349", "", "   No returns after 7 days"],
}
for name, lines in RECEIPTS.items():
    img = Image.new("RGB", (420, 60 + 30 * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((24, 24 + i * 30), line, fill="black")
    img.save(OUT / name)
print("Created", ", ".join(RECEIPTS), "in", OUT)
