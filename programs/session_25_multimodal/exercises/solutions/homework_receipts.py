"""Session 25 homework - solution: extract every image in a folder with Gemini and total them."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import pathlib, sys
from google.genai import types
from pydantic import BaseModel
from common.config import gemini_client, gemini_config, GEMINI_MODEL


class Receipt(BaseModel):
    merchant: str
    total: float


folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[2] / "data")
client, grand = gemini_client(), 0.0
for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg")):
    part = types.Part.from_bytes(data=p.read_bytes(), mime_type="image/png" if p.suffix == ".png" else "image/jpeg")
    r = client.models.generate_content(model=GEMINI_MODEL, contents=[part, "Extract merchant and total. If not a receipt, total=0."],
                                       config=gemini_config(response_mime_type="application/json", response_schema=Receipt)).parsed
    grand += r.total
    print(f"{p.name:20} {r.merchant:30} {r.total:10.2f}")
print("GRAND TOTAL:", round(grand, 2))
