# Module 4 Cheat Sheet: Customizing Models (Sessions 20-23)

## Prompt, RAG or fine-tune? (Session 20)

| Goal | Best tool |
|---|---|
| Better instructions or format | Prompt engineering (try it first, it's cheapest) |
| Knowledge that changes, or private documents | **RAG** |
| A consistent style, tone or format; a narrow task done cheaply | **Fine-tuning** |
| Teach new facts | RAG, not fine-tuning |

**Data quality beats quantity:** hundreds of clean, reviewed examples. Watch train AND eval loss: if eval loss rises
while train loss falls, you are overfitting.

## GPU memory rules of thumb (Sessions 21, 23)

| Use | Bytes per parameter | 7B model |
|---|---|---|
| Full fine-tuning (weights + gradients + Adam) | about 16 | about 112 GB |
| Inference in 16-bit | 2 | about 14 GB |
| Inference, 8-bit | 1 | about 7 GB |
| Inference, 4-bit (Q4) | about 0.55-0.6 | about 4 GB |

Add about 20% for activations and the KV cache.

## LoRA and QLoRA (Session 21)
- **LoRA**: freeze the model; train two small matrices per layer, B (d×r) and A (r×d). Under 1% of the weights.
- **QLoRA**: the same, but the frozen base model is loaded in **4-bit NF4**, so a 7B model trains on a free Colab T4.
- Typical settings: `r=16, lora_alpha=32, target_modules="all-linear"`, learning rate 2e-4.
- **Merge** the adapter into the weights for serving (`merge_and_unload()`), or share just the adapter (tens of MB).

## Alignment (Session 22)

| Method | Learns from | Notes |
|---|---|---|
| RLHF (PPO) | a reward model trained on human preferences | powerful, complex |
| **DPO** | chosen/rejected pairs directly | simple; `beta` = how far it may move from the reference |
| **GRPO / RLVR** | rewards that **code can check** (correct answer, tests pass, format) | how reasoning models learn |

```
# GRPO in TRL: reward functions return one score per answer
def correctness_reward(completions, answer, **kwargs): ...
trainer = GRPOTrainer(model=MODEL, reward_funcs=[format_reward, correctness_reward],
                      args=GRPOConfig(num_generations=4, ...), train_dataset=data)
```
Watch out for **reward hacking**: the model maximises exactly what you measure.

## Running models locally (Session 23)

| Tool | Use |
|---|---|
| **Ollama** | `ollama pull llama3.2` then `ollama run llama3.2`; an OpenAI-compatible API at `localhost:11434/v1` |
| Hugging Face Transformers | `pipeline("text-generation", model=...)` in Python |
| vLLM | a fast GPU server for many users: `vllm serve <model>` |
| GGUF + Q4_K_M | the usual quantized format and size for laptops |

The same OpenAI SDK code works locally: `OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")`.
