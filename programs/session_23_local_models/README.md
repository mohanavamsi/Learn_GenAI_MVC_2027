# Session 23 – Running Open Models Locally (Programs)

> **Level:** 🟡 Intermediate · **API key:** not needed (models run on your computer with Ollama) · **GPU:** no (8 GB RAM recommended)

**No API keys.** Install Ollama from https://ollama.com, then run `ollama pull llama3.2` and `ollama pull nomic-embed-text`.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `05_memory_calculator.py` | Params × bytes per param; Q4 is about a quarter of FP16 |
| 2 | `01_ollama_basics.py` | A local chat and streaming |
| 3 | `02_openai_compatible.py` | The same OpenAI SDK pointed at localhost |
| 4 | `Modelfile` | `ollama create mvc-tutor -f Modelfile`: a custom persona |
| 5 | `03_offline_rag.py` | Turn off Wi-Fi; the RAG still works |
| 6 | `04_hf_transformers.py` | Hugging Face Transformers directly |

vLLM (GPU server): `pip install vllm && vllm serve Qwen/Qwen2.5-7B-Instruct`. It serves an OpenAI-compatible API on port 8000.
