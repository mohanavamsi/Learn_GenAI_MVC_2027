title: Parameter-Efficient Fine-tuning - LoRA & QLoRA Hands-on
module: Module 4 - Customizing Models

# Session Overview

Full fine-tuning of a 7B model needs over 100 GB of GPU memory. **LoRA** (Low-Rank Adaptation) trains less than 1% of the parameters by adding small "adapter" matrices. **QLoRA** goes further by loading the frozen base model in 4-bit precision, so you can fine-tune 7-8B models on a single consumer or free Colab GPU. Today we understand the math intuition and fine-tune an 8B-class model end to end.

## Learning Objectives

- Understand why full fine-tuning is memory-hungry
- Explain LoRA: low-rank matrices, rank, alpha, target modules
- Explain QLoRA: 4-bit NF4 quantization, double quantization, paged optimizers
- Choose LoRA hyperparameters sensibly
- Fine-tune with PEFT + TRL (and know the faster Unsloth option)
- Merge adapters, save, share on Hugging Face, and run inference
- Serve multiple adapters on one base model

## Prerequisites

- Session 20
- Colab T4 (16 GB) or better; `pip install transformers peft trl bitsandbytes accelerate datasets`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Fine-tuning 8 billion parameters on a free GPU |
| 05:00 - 12:00 | GPU memory math | Why full fine-tuning is expensive |
| 12:00 - 24:00 | LoRA | Low-rank intuition, hyperparameters |
| 24:00 - 32:00 | QLoRA | 4-bit quantization and memory tricks |
| 32:00 - 50:00 | Hands-on | QLoRA fine-tune of an 8B-class model; merge; inference |
| 50:00 - 55:00 | Tips & pitfalls | Hyperparameters, data, serving |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 22 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! A few years ago, fine-tuning a large language model was only for big tech labs with racks of GPUs. Today I'll fine-tune an 8-billion-parameter model on a single free Google Colab GPU, in under an hour. The adapter file we produce is just tens of megabytes. Two techniques made this possible: LoRA and QLoRA. Let's understand them and use them.

# Part 2 - GPU Memory Math (05:00 - 12:00)

For full fine-tuning with the Adam optimizer in mixed precision, a rough rule is **~16 bytes per parameter**:

| Component | Bytes per parameter |
|---|---|
| Weights (BF16) | 2 |
| Gradients (BF16) | 2 |
| Adam optimizer states (two FP32 moments) | 8 |
| FP32 master weights | 4 |
| Total | ~16 (plus activations) |

```
7B model x 16 bytes = ~112 GB  ->  needs multiple 80 GB GPUs
Inference only (BF16): 7B x 2 bytes = ~14 GB
```

The weights themselves aren't the problem; the **gradients and optimizer states for every parameter** are. LoRA removes those for 99%+ of parameters.

# Part 3 - LoRA (12:00 - 24:00)

## The key insight

Research found that the *change* in weights during fine-tuning has a **low intrinsic rank**: it can be described with much less information than the full matrix.

So instead of updating a large weight matrix W (size d x d), LoRA **freezes W** and learns two small matrices, A (d x r) and B (r x d), with rank r much smaller than d:

```
W_new = W (frozen)  +  (alpha / r) * B @ A   (trainable, low rank)

Example: d = 4096, r = 16
Full update:  4096 x 4096       = 16,777,216 parameters
LoRA update:  4096x16 + 16x4096 =    131,072 parameters  (0.8%)
```

> Analogy: instead of repainting an entire house to change its look, you add a few carefully chosen decorations. The house (base model) stays the same; the decorations (adapters) are small, cheap, and you can swap different sets for different occasions.

## Benefits

- **Memory:** gradients and optimizer states only for adapters.
- **Storage:** adapters are megabytes instead of a full model copy of gigabytes.
- **Modularity:** one base model + many swappable adapters (one per customer or task).
- **No inference latency** once adapters are merged into the weights.
- **Less forgetting:** base weights are untouched.

## Hyperparameters

| Hyperparameter | Meaning | Typical values |
|---|---|---|
| `r` (rank) | Capacity of the adapter | 8-64; 16 is a good default |
| `lora_alpha` | Scaling factor for the update | Often r or 2r |
| `target_modules` | Which layers get adapters | Attention projections (q, k, v, o) and MLP (gate, up, down); "all-linear" is a strong default |
| `lora_dropout` | Dropout on adapter inputs | 0-0.1 |
| Learning rate | Higher than full fine-tuning | 1e-4 to 2e-4 |

# Part 4 - QLoRA (24:00 - 32:00)

**QLoRA** (Dettmers et al., 2023) combines LoRA with a **4-bit quantized** frozen base model:

| Technique | What it does |
|---|---|
| 4-bit NormalFloat (NF4) | A 4-bit data type designed for normally distributed weights; the base model takes ~1/4 of BF16 memory |
| Double quantization | Also quantizes the quantization constants, saving a little more memory |
| Paged optimizers | Moves optimizer memory between GPU and CPU to survive memory spikes |
| Compute in BF16/FP16 | Weights are de-quantized on the fly for each computation; adapters train in higher precision |

```
8B model in 4-bit: ~5-6 GB for weights + adapters + activations  ->  fits on a 16 GB T4
```

QLoRA is close to 16-bit LoRA quality in most reported results, at a fraction of the memory. The trade-off is that it trains more slowly because of the de-quantization overhead.

# Part 5 - Hands-on: QLoRA Fine-tune (32:00 - 50:00)

Task: teach a model to turn messy customer messages into a structured JSON support ticket.

```
# Simplified from 3_Python_Programs/session_21_lora_qlora/02_qlora_train.py
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE = "Qwen/Qwen2.5-7B-Instruct"     # or meta-llama/Llama-3.1-8B-Instruct (accept the license first)

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,     # bfloat16 on Ampere+ GPUs
)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

data = load_dataset("json", data_files="tickets.jsonl", split="train").train_test_split(0.1, seed=0)
# each line: {"messages": [{"role":"system",...},{"role":"user","content":"<messy message>"},
#                          {"role":"assistant","content":"{\"category\":...,\"priority\":...}"}]}

args = SFTConfig(
    output_dir="ticket-lora",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,                   # below 1 = a fraction of the steps (3% warm-up)
    logging_steps=10,
    eval_strategy="steps", eval_steps=50,
    fp16=True,
    gradient_checkpointing=True,          # trade compute for memory
    optim="paged_adamw_8bit",
    max_length=1024,
)

trainer = SFTTrainer(model=model, args=args, peft_config=lora, processing_class=tok,
                     train_dataset=data["train"], eval_dataset=data["test"])
trainer.model.print_trainable_parameters()     # e.g. "trainable: 40M || all: 7.6B || 0.53%"
trainer.train()
trainer.save_model("ticket-lora")              # saves only the adapter (tens of MB)
```

## Inference with the adapter

```
# Simplified from 3_Python_Programs/session_21_lora_qlora/03_infer_and_merge.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, "ticket-lora")
tok = AutoTokenizer.from_pretrained(BASE)

msg = [{"role": "user", "content": "hi my order 4432 hasnt come its been 2 weeks!!! need it for wedding saturday"}]
ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=150, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

## Merge and share

```
merged = model.merge_and_unload()          # fold adapters into the base weights
merged.save_pretrained("ticket-model-merged")
tok.save_pretrained("ticket-model-merged")
# model.push_to_hub("your-username/ticket-lora")   # share just the adapter on Hugging Face
```

!! Mention Unsloth: an open-source library with optimized kernels that makes LoRA/QLoRA training about 2x faster with less memory, and offers ready-made Colab notebooks. Great for viewers with limited GPUs.

# Part 6 - Tips & Pitfalls (50:00 - 55:00)

| Tip / pitfall | Detail |
|---|---|
| Start with defaults | r=16, alpha=32, all-linear, LR 2e-4, 1-3 epochs |
| Too high LR | Loss spikes or garbled output; lower to 1e-4 |
| Too many epochs | Overfitting; watch eval loss, use early stopping |
| Chat template | Always format with the base model's template |
| Train on completions only | Mask the prompt tokens so the model learns the responses |
| Merging a 4-bit model | Merge onto a 16-bit copy of the base model for best quality |
| Serving many adapters | vLLM and TGI can serve multiple LoRA adapters on one base model |
| Evaluate | JSON validity rate, field accuracy, vs prompted base model |

## Other PEFT methods

**DoRA** (weight-decomposed LoRA), **prefix tuning**, **prompt tuning**, **IA3**. LoRA/QLoRA remain the most popular in practice.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Full fine-tuning needs ~16 bytes/parameter, mostly gradients and optimizer states.
- LoRA freezes the base model and trains small low-rank matrices B x A.
- QLoRA loads the base in 4-bit NF4, so 7-8B models fit on a single 16 GB GPU.
- Adapters are small, swappable and mergeable.
- Defaults: r=16, alpha=32, all-linear targets, LR ~2e-4.

## Quiz

1. Why does full fine-tuning need so much memory?
2. In LoRA, which weights are trained?
3. How many trainable parameters does a rank-8 LoRA add to a 1024 x 1024 matrix?
4. What does QLoRA quantize, and to what?
5. Name two benefits of keeping adapters separate from the base model.

### Answers

1. It stores gradients and optimizer states (plus master weights) for every parameter.
2. Only the small low-rank matrices A and B; the base weights are frozen.
3. 1024x8 + 8x1024 = 16,384.
4. The frozen base model weights, to 4-bit NormalFloat (NF4).
5. Small storage, swapping tasks on one base model, easy sharing, no damage to base weights.

## Homework

1. Create 300+ examples for a structured-output task and run QLoRA on Colab.
2. Compare r=8 vs r=32 on your eval set.
3. Push your adapter to Hugging Face and share the link in the comments.

## Next session

> Session 22: RLHF, DPO and alignment. How models learn to be helpful, honest and harmless from human preferences, and how you can run DPO yourself. See you on MVC!
