"""Session 23 homework - solution: speed + answers for several local models."""
import ollama

MODELS = ["llama3.2", "qwen2.5:7b"]          # pull them first with `ollama pull <name>`
PROMPTS = ["Explain RAG in 2 sentences.", "Translate 'good morning' to Hindi and Telugu."]
for m in MODELS:
    for p in PROMPTS:
        try:
            r = ollama.chat(model=m, messages=[{"role": "user", "content": p}])
            tps = r["eval_count"] / (r["eval_duration"] / 1e9)
            print(f"[{m}] {tps:5.1f} tok/s | {p}\n   {r['message']['content'][:150]}")
        except Exception as e:
            print(f"[{m}] skipped: {e}")
