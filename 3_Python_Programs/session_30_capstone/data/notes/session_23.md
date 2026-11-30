title: Running Open Models Locally - Ollama, Quantization & Hugging Face
module: Module 4 - Customizing Models

# Session Overview

You don't always need a cloud API. Open-weight models can run on your laptop with **no internet, no per-token cost and full privacy**. Today we learn the local AI stack: Hugging Face as the model hub, quantization (GGUF, AWQ, GPTQ) to shrink models, Ollama and llama.cpp for easy local inference, and vLLM for high-throughput serving. We'll build a fully offline RAG chatbot.

## Learning Objectives

- Navigate Hugging Face: model cards, licenses, sizes, formats
- Estimate the memory a model needs at different precisions
- Understand quantization formats and their trade-offs
- Run models with Ollama (CLI, REST API, Python) and LM Studio
- Run models with Hugging Face Transformers directly
- Serve models with vLLM using an OpenAI-compatible API
- Build an offline RAG chatbot with local LLM and local embeddings

## Prerequisites

- Sessions 13-14, 21
- Install Ollama from ollama.com; `pip install ollama chromadb`
- 8 GB+ RAM (16 GB recommended)

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Airplane mode on, AI still working |
| 05:00 - 13:00 | Why local & Hugging Face | Benefits, model hub, licenses |
| 13:00 - 25:00 | Memory & quantization | Bytes per parameter, GGUF, AWQ, GPTQ, quality impact |
| 25:00 - 33:00 | Local runtimes | Ollama, llama.cpp, LM Studio, Transformers, vLLM |
| 33:00 - 50:00 | Hands-on | Ollama CLI/API, Modelfile, offline RAG |
| 50:00 - 55:00 | Choosing hardware & models | Practical guide |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Module 5 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Watch this: I'm turning on airplane mode. No Wi-Fi, no internet. Now I ask my AI: "Summarize this confidential document." It works! The model runs entirely on my laptop. No data leaves my machine, no API bill. Today you'll set this up yourself in about 10 minutes.

# Part 2 - Why Local & Hugging Face (05:00 - 13:00)

## Why run models locally?

| Benefit | Detail |
|---|---|
| Privacy | Sensitive data (medical, legal, company) never leaves the device |
| Cost | No per-token fees; great for high volume or experimentation |
| Offline | Works without internet: field work, secure environments |
| Control | Pick exact versions; customize; no surprise model changes |
| Learning | Understand what's happening under the hood |

Trade-offs: smaller models are less capable than frontier APIs; you manage hardware, updates and scaling.

## Hugging Face: the GitHub of AI

- **Model hub:** hundreds of thousands of models; **model cards** document training, intended use, limits and license.
- **Datasets hub** and **Spaces** (hosted demos).
- **Libraries:** Transformers, Datasets, PEFT, TRL, Accelerate.
- **Gated models:** some (e.g. Llama) require accepting a license on the website and logging in with `huggingface-cli login`.

!! Always check the license on the model card: Apache 2.0 and MIT are permissive; some community licenses have usage restrictions; some models are research-only.

# Part 3 - Memory & Quantization (13:00 - 25:00)

## Memory estimation for inference

```
memory (GB) ~= parameters (billions) x bytes per parameter  (+ ~10-20% for KV cache & overhead)
```

| Precision | Bytes/param | 8B model | 70B model |
|---|---|---|---|
| FP32 | 4 | 32 GB | 280 GB |
| FP16 / BF16 | 2 | 16 GB | 140 GB |
| INT8 / Q8 | 1 | 8 GB | 70 GB |
| 4-bit (Q4) | ~0.5-0.6 | ~5 GB | ~40 GB |

## What is quantization?

Storing weights with fewer bits: mapping many possible values to fewer levels, with a scale factor per group of weights. 4-bit quantization typically loses only a small amount of quality while cutting memory by about 4x vs FP16.

> It's like compressing a photo from RAW to a high-quality JPEG: much smaller, and you barely notice the difference, unless you compress too far.

## Formats

| Format | Used by | Notes |
|---|---|---|
| GGUF | llama.cpp, Ollama, LM Studio | CPU + GPU, great for laptops and Macs; many quant levels |
| GPTQ | GPU inference (Transformers, vLLM) | Post-training quantization calibrated on sample data |
| AWQ | GPU inference (vLLM, TGI) | Activation-aware; protects important weights |
| bitsandbytes (NF4/INT8) | Transformers, QLoRA training | Quantize on load, easy |
| MLX | Apple Silicon | Optimized for Mac unified memory |

## GGUF quant levels (common names)

| Level | Size vs FP16 | Quality |
|---|---|---|
| Q8_0 | ~50% | Nearly identical |
| Q6_K | ~41% | Excellent |
| Q5_K_M | ~35% | Very good |
| Q4_K_M | ~30% | Good, the popular default |
| Q3_K / Q2_K | ~20-25% | Noticeable degradation |

**Rule of thumb:** a bigger model at Q4 usually beats a smaller model at FP16 with the same memory.

# Part 4 - Local Runtimes (25:00 - 33:00)

| Tool | Best for | Interface |
|---|---|---|
| Ollama | Easiest setup; one-command models | CLI, REST API, Python/JS libraries, OpenAI-compatible endpoint |
| llama.cpp | Maximum control; runs almost anywhere | CLI, server |
| LM Studio | GUI for non-developers; model browser | Desktop app + local server |
| Hugging Face Transformers | Research, fine-tuning, custom code | Python |
| vLLM | High-throughput production serving on GPUs | OpenAI-compatible server |
| TGI, SGLang, TensorRT-LLM | Production serving alternatives | Servers |

**vLLM's key ideas:** PagedAttention (efficient KV-cache memory management) and continuous batching (new requests join a running batch). This gives many times the throughput of naive serving.

# Part 5 - Hands-on (33:00 - 50:00)

## Demo 1: Ollama in the terminal

```
ollama pull llama3.2          # ~2 GB, 3B parameters
ollama run llama3.2           # chat in the terminal
ollama pull qwen2.5:7b        # a stronger 7B model (~4.7 GB, Q4)
ollama list                   # installed models
ollama ps                     # running models and memory use
```

## Demo 2: Ollama from Python and REST

```
# Simplified from 3_Python_Programs/session_23_local_models/01_ollama_basics.py
import ollama

r = ollama.chat(model="llama3.2", messages=[
    {"role": "system", "content": "You are a concise tutor."},
    {"role": "user", "content": "Explain quantization in 3 sentences."}])
print(r["message"]["content"])

for chunk in ollama.chat(model="llama3.2", stream=True,
                         messages=[{"role": "user", "content": "Write a haiku about GPUs."}]):
    print(chunk["message"]["content"], end="", flush=True)
```

```
curl http://localhost:11434/api/chat -d '{"model": "llama3.2", "messages": [{"role": "user", "content": "Hi"}], "stream": false}'
```

## Demo 3: A custom model with a Modelfile

```
# Modelfile
FROM llama3.2
PARAMETER temperature 0.3
SYSTEM """You are MVC Tutor. Explain AI concepts simply, with one analogy and one practice question."""
```

```
ollama create mvc-tutor -f Modelfile
ollama run mvc-tutor "What is a vector database?"
```

You can also import your own fine-tuned GGUF from Session 21 with `FROM ./my-model.gguf`.

## Demo 4: Fully offline RAG

```
# Simplified from 3_Python_Programs/session_23_local_models/03_offline_rag.py (local embeddings + local LLM, no internet needed after setup)
import ollama, chromadb

# one-time: ollama pull nomic-embed-text ; ollama pull qwen2.5:7b
def embed(texts):
    return ollama.embed(model="nomic-embed-text", input=texts)["embeddings"]

docs = open("private_notes.txt", encoding="utf-8").read().split("\n\n")   # paragraphs as chunks
col = chromadb.PersistentClient("./offline_db").get_or_create_collection("notes")
if col.count() == 0:
    col.add(ids=[str(i) for i in range(len(docs))], documents=docs, embeddings=embed(docs))

while True:
    q = input("\nQuestion: ")
    hits = col.query(query_embeddings=embed([q]), n_results=4)["documents"][0]
    context = "\n---\n".join(hits)
    r = ollama.chat(model="qwen2.5:7b", messages=[
        {"role": "system", "content": "Answer only from the context. If it's not there, say so."},
        {"role": "user", "content": f"<context>\n{context}\n</context>\n\nQuestion: {q}"}])
    print(r["message"]["content"])
```

Turn off Wi-Fi on camera and run it.

## Demo 5: Hugging Face Transformers directly

```
from transformers import pipeline
chat = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
print(chat([{"role": "user", "content": "Name 3 uses of local LLMs."}], max_new_tokens=120)
      [0]["generated_text"][-1]["content"])
```

## Demo 6: vLLM server (GPU machine)

```
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192
# Now any OpenAI-compatible client can call http://localhost:8000/v1/chat/completions
```

# Part 6 - Choosing Hardware & Models (50:00 - 55:00)

| Your hardware | What runs well |
|---|---|
| 8 GB RAM laptop, no GPU | 1-3B models at Q4 (Llama 3.2 3B, Qwen 2.5 3B, Gemma small, Phi) |
| 16 GB RAM / Apple M-series | 7-8B models at Q4-Q5 comfortably |
| 32-64 GB Apple M-series (unified memory) | 14-32B models; 70B at low quantization on 64 GB |
| NVIDIA GPU 8-12 GB VRAM | 7-8B at Q4 fully on GPU, fast |
| NVIDIA 24 GB (e.g. RTX 4090) | 14-32B at Q4; fine-tuning 7-8B with QLoRA |
| Server GPUs (A100/H100) | 70B+ with vLLM for many users |

## Tips

- Start small (3B), move up until speed becomes unacceptable.
- Pick models by task: coding models for code, multilingual models for Indian languages.
- Context length uses memory too (KV cache); don't set it higher than needed.
- Local models hallucinate more than frontier models; RAG and narrow tasks help.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Local models give privacy, zero marginal cost and offline capability.
- Memory ~ parameters x bytes per parameter; 4-bit shrinks it about 4x.
- GGUF + Ollama/llama.cpp for laptops; AWQ/GPTQ + vLLM for GPU servers.
- Ollama: pull, run, Python API, Modelfiles for custom behavior.
- A fully offline RAG system is possible with local embeddings + local LLM.

## Quiz

1. How much memory does a 13B model need in FP16? In 4-bit?
2. Which format do Ollama and llama.cpp use?
3. What two ideas make vLLM fast?
4. What's a Modelfile used for?
5. Bigger model at Q4 or smaller model at FP16 with the same memory, which usually wins?

### Answers

1. About 26 GB in FP16; about 7-8 GB in 4-bit.
2. GGUF.
3. PagedAttention and continuous batching.
4. Creating a custom Ollama model: base model, parameters, system prompt, adapters.
5. Usually the bigger model at Q4.

## Homework

1. Install Ollama and compare 3 local models on 5 prompts (quality and speed).
2. Build the offline RAG chatbot over your own notes.
3. Create a custom Modelfile persona and share it in the comments.

## Next session

> Module 4 done! Module 5 goes beyond text. Session 24: image generation: GANs, VAEs and diffusion models, and generating images with Stable Diffusion in code. See you on MVC!
