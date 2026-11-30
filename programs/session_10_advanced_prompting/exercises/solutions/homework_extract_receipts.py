"""Session 10 homework - solution (Gemini)."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from pydantic import BaseModel
from common.config import gemini_client, gemini_config, GEMINI_MODEL


class Receipt(BaseModel):
    merchant: str
    date: str
    amount: float
    currency: str


TEXTS = ["Paid Rs 450 at Chai Point on 3 Nov 2026", "Uber trip 12/10/2026 - INR 312.50",
         "Amazon order delivered 1 Oct 2026, total charged $23.99", "Swiggy: Rs.689 on 28-Sep-2026",
         "Electricity bill TSSPDCL Oct 2026 amount 1,245 rupees, paid 5 Nov 2026"]
client = gemini_client()
for t in TEXTS:
    r = client.models.generate_content(model=GEMINI_MODEL, contents=f"Extract the receipt: {t}",
                                       config=gemini_config(response_mime_type="application/json", response_schema=Receipt))
    print(r.parsed)
