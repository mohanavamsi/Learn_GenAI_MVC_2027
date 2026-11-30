"""
Session 12 - Part 6, Demo 2 - Prompt caching with Gemini.

Gemini 2.5 models cache repeated prefixes IMPLICITLY (automatic, discounted).
cached_content_token_count shows the hit. Keep the big static part first and identical.
(For guaranteed savings Gemini also has EXPLICIT caches: client.caches.create(...).)

Run: python 02_prompt_caching_gemini.py      (run 00_make_manual.py first)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import time
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

client = gemini_client()
manual = data_path(__file__, "manual.txt").read_text(encoding="utf-8")


def ask(question):
    t0 = time.time()
    r = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=f"<manual>\n{manual}\n</manual>\n\nQuestion: {question}",     # static prefix + dynamic end
        config=gemini_config(system_instruction="Answer using only the manual.", max_output_tokens=200))
    u = r.usage_metadata
    print(f"{time.time() - t0:5.2f}s | input={u.prompt_token_count} cached={u.cached_content_token_count or 0} | {question}")
    return r.text


print(ask("How do I reset the device?"))
ask("What is the warranty period?")
ask("How long does charging take?")
print("(Implicit cache hits are best-effort; if 'cached' stays 0, run it again within a minute.)")
