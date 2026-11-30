"""
Session 12 - Creates data/manual.txt, a long (~4,000 token) product manual
used by the token-counting and caching demos.
Run once: python 00_make_manual.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import data_path

sections = []
topics = ["Getting started", "Charging", "Pairing with Bluetooth", "Noise cancellation", "Firmware updates",
          "Resetting the device", "Battery care", "Cleaning", "Troubleshooting audio", "Warranty",
          "Safety information", "Technical specifications"]
for i, t in enumerate(topics, 1):
    body = (f"This section explains {t.lower()} for the MVC SoundPro X2 headphones. "
            f"Read every step carefully before you begin. ") * 6
    detail = {
        "Resetting the device": "To reset, hold the power and volume-down buttons together for 10 seconds until the LED flashes red three times.",
        "Warranty": "The warranty period is 18 months from the date of purchase and covers manufacturing defects only.",
        "Firmware updates": "Update firmware with the MVC Audio app: Settings > Device > Firmware > Check for updates.",
        "Charging": "A full charge takes 2 hours with USB-C; 10 minutes of fast charging gives 5 hours of playback.",
    }.get(t, "")
    sections.append(f"Section {i}: {t}\n{body}{detail}\n")
path = data_path(__file__, "manual.txt")
path.parent.mkdir(exist_ok=True)
path.write_text("MVC SoundPro X2 - User Manual\n\n" + "\n".join(sections), encoding="utf-8")
print("Created", path, f"({len(path.read_text().split())} words)")
