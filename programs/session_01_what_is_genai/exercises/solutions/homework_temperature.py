"""Session 1 homework - solution (uses Gemini; swap in OpenAI the same way)."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

PROMPT = "Invent a name for a new Indian street food that combines dosa and pizza."
client = gemini_client()
for temp in [0.0, 1.2]:
    print(f"\n--- temperature {temp} ---")
    for i in range(3):
        r = client.models.generate_content(model=GEMINI_MODEL, contents=PROMPT,
                                           config=gemini_config(temperature=temp, max_output_tokens=60))
        print(f"  {i + 1}: {(r.text or '').strip()}")
# Observation: at 0.0 the names repeat; at 1.2 every run gives a new idea.
