"""
Session 20 - Part 4 - Generate a SYNTHETIC fine-tuning dataset with a strong model (Gemini).

Goal style ("MVC tutor"): a short explanation + an analogy + one practice question.
A strong model drafts answers; YOU must review them before training (quality over quantity!).
Output: data/train.jsonl in chat format - one {"messages": [...]} example per line.

Run:      python 01_make_dataset_gemini.py      (18 requests - one per topic)
Note:     this OVERWRITES the 16 hand-checked examples in data/train.jsonl. Copy that file first.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

TOPICS = ["overfitting", "embeddings", "gradient descent", "tokenization", "attention", "temperature",
          "RAG", "fine-tuning", "LoRA", "vector databases", "prompt injection", "hallucination",
          "softmax", "backpropagation", "context window", "quantization", "diffusion models", "agents"]
STYLE = ("Answer in exactly 3 lines:\n1) a one-sentence explanation for a beginner\n"
         "2) 'Analogy:' followed by an everyday analogy\n3) 'Practice:' followed by one practice question")

# STEP 1: one question per topic, answered in the target style
client = gemini_client()
out = data_path(__file__, "train.jsonl"); out.parent.mkdir(exist_ok=True)
with out.open("w", encoding="utf-8") as f:
    for t in TOPICS:
        q = f"What is {t}?"
        a = client.models.generate_content(model=GEMINI_MODEL, contents=q,
                                           config=gemini_config(system_instruction=STYLE, max_output_tokens=200)).text or ""
        a = a.strip()
        # STEP 2: save it in the chat format that SFT trainers expect
        f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}) + "\n")
        print("added:", q)
print("Wrote", out, "- REVIEW every example before training!")
