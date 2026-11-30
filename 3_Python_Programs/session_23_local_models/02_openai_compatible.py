"""
Session 23 - Bonus - Ollama speaks the OpenAI API format.
The SAME OpenAI SDK code from earlier sessions works with a local model by changing base_url.

Run: python 02_openai_compatible.py      (Ollama must be running)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from openai import OpenAI
from common.config import OLLAMA_MODEL

local = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # key is ignored locally
r = local.chat.completions.create(model=OLLAMA_MODEL, messages=[{"role": "user", "content": "Name 3 uses of local LLMs."}])
print(r.choices[0].message.content)
