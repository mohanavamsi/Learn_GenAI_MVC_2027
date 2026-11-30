"""
Session 14 - Creates two sample PDFs in data/docs/ to chat with:
   HR_Handbook.pdf, Product_Manual.pdf
Run once: python 00_make_docs.py    (or put your own PDFs in data/docs/)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from common.config import data_path

DOCS = {
    "HR_Handbook.pdf": [
        ["MVC Learning - HR Handbook", "Section 4.1 Working hours: 9:30 am to 6:30 pm, Monday to Friday.",
         "Section 4.2 Leave: Full-time employees receive 24 days of paid leave per calendar year.",
         "Unused leave of up to 10 days may be carried forward to the next year.",
         "Section 4.3 Sick leave: 12 days per year; a medical certificate is needed for 3+ consecutive days."],
        ["Section 5 Work from home: employees may work from home up to 2 days per week with manager approval.",
         "Section 6 Expenses: claims must be submitted within 30 days with original receipts.",
         "Travel: economy class for flights under 6 hours. Daily meal allowance: Rs 1,200.",
         "Section 7 Laptops are refreshed every 3 years. VPN is mandatory outside the office."],
    ],
    "Product_Manual.pdf": [
        ["MVC SoundPro X2 - User Manual", "Charging: a full charge takes 2 hours with USB-C.",
         "Fast charge: 10 minutes gives 5 hours of playback. Battery life is up to 40 hours.",
         "Reset: hold power and volume-down for 10 seconds until the LED flashes red three times."],
        ["Warranty: 18 months from the date of purchase, covering manufacturing defects only.",
         "Water resistance: IPX4 - splash resistant, not waterproof.",
         "Firmware: update with the MVC Audio app under Settings > Device > Firmware."],
    ],
}
folder = data_path(__file__, "docs")
folder.mkdir(parents=True, exist_ok=True)
for name, pages in DOCS.items():
    c = canvas.Canvas(str(folder / name), pagesize=A4)
    for lines in pages:
        for i, line in enumerate(lines):
            c.setFont("Helvetica-Bold" if i == 0 and lines is pages[0] else "Helvetica", 11)
            c.drawString(60, 780 - i * 22, line)
        c.showPage()
    c.save()
    print("Created", folder / name)
