title: Fine-tuning Fundamentals - SFT and When to Fine-tune vs RAG
module: Module 4 - Customizing Models

# Session Overview

Prompting and RAG change what you *give* the model. **Fine-tuning** changes the model itself by continuing training on your own examples. It's powerful but often misused. Today we learn what fine-tuning does well and badly, how supervised fine-tuning (SFT) works, how to prepare a high-quality dataset, and how to run a first full fine-tune of a small model.

## Learning Objectives

- Explain fine-tuning and how it differs from pretraining, prompting and RAG
- Decide when fine-tuning is the right tool, using a decision framework
- Understand full fine-tuning vs parameter-efficient methods
- Prepare instruction datasets in chat format; know data quality rules
- Understand training hyperparameters, overfitting and catastrophic forgetting
- Run a supervised fine-tune of a small model with Hugging Face TRL
- Evaluate a fine-tuned model against the base model

## Prerequisites

- Sessions 7, 14
- A GPU helps (free Google Colab T4 is enough for the demo)
- `pip install transformers datasets trl accelerate`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | A tiny model beats a giant one on a narrow task |
| 05:00 - 15:00 | What fine-tuning is | Types of fine-tuning; what it changes |
| 15:00 - 25:00 | When to fine-tune | Decision framework vs prompting and RAG |
| 25:00 - 35:00 | Data preparation | Formats, quality, quantity, synthetic data |
| 35:00 - 50:00 | Hands-on | SFT of a small model with TRL |
| 50:00 - 55:00 | Pitfalls & evaluation | Overfitting, forgetting, evals |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 21 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome to Module 4 on MVC! A company needed to classify 5 million support tickets into 40 very specific internal categories. A giant general model with a long prompt got 82% accuracy, and it was slow and expensive. They fine-tuned a model 50 times smaller on 3,000 labeled examples: 94% accuracy, 20x cheaper, 10x faster. That's the promise of fine-tuning. But get it wrong and you waste weeks. Let's learn when and how.

# Part 2 - What is Fine-tuning? (05:00 - 15:00)

**Fine-tuning** = taking a pretrained model and continuing to train it on a smaller, task-specific dataset, so its weights adapt to your task, style or domain.

| Type | Data | Purpose |
|---|---|---|
| Continued pretraining | Large raw domain text (medical papers, legal documents) | Learn domain vocabulary and knowledge |
| Supervised fine-tuning (SFT) / instruction tuning | (prompt, ideal response) pairs | Follow a format, style, behavior or task |
| Preference tuning (RLHF, DPO) | (prompt, better response, worse response) | Prefer certain kinds of responses (Session 22) |
| Reinforcement fine-tuning | Prompts + a grader that scores outputs | Improve on tasks with verifiable answers |

## What fine-tuning is good and bad at

| Good at | Bad at |
|---|---|
| Consistent output format and style | Adding lots of new factual knowledge reliably |
| Brand voice, tone | Keeping knowledge up to date |
| Narrow classification/extraction tasks | Tasks that need citations to sources |
| Shortening prompts (behavior "baked in") | Fixing a fundamentally weak base model |
| Making a small model match a big one on one task (distillation) | Being cheap to iterate compared with prompting |

> Fine-tuning teaches the model HOW to respond, more than WHAT facts to know. Think of a new doctor: medical school is pretraining. A residency in cardiology is fine-tuning: it shapes how they work. But for today's patient's lab results, they read the chart, and that's RAG.

## Full fine-tuning vs PEFT

- **Full fine-tuning** updates **all** weights. Best quality potential, but needs lots of GPU memory (a 7B model needs ~100+ GB with optimizer states) and produces a full model copy per task.
- **Parameter-efficient fine-tuning (PEFT)** such as LoRA updates a tiny fraction of parameters. That means much less memory, small adapter files, and usually near-full quality. **Session 21** covers this in depth.

# Part 3 - When to Fine-tune: Decision Framework (15:00 - 25:00)

Follow this order: **prompt engineering, then RAG, then fine-tuning**.

1. **Can better prompting solve it?** Try clear instructions, few-shot examples, a stronger model. Cheapest and fastest.
2. **Is the problem missing knowledge?** Use RAG.
3. **Is the problem behavior, format, style, latency or cost at scale?** Consider fine-tuning.
4. **Do you have (or can you create) hundreds to thousands of high-quality examples?** If not, don't fine-tune yet.
5. **Can you evaluate it?** You need a test set to prove the fine-tuned model is better.

| Scenario | Best approach |
|---|---|
| Chatbot must answer from 2,000 policy documents | RAG |
| Output must always follow a complex JSON format and tone | Prompting + structured outputs; fine-tune if still inconsistent |
| Classify millions of items cheaply and fast | Fine-tune a small model |
| Model must write in your company's very specific voice | Fine-tuning (plus prompting) |
| Medical assistant needs current drug info and a careful clinical style | RAG + fine-tuning |
| Run on-device / offline | Fine-tune a small open model |

## Where can you fine-tune?

- **Open models** (Llama, Qwen, Mistral, Gemma) with Hugging Face, Unsloth, Axolotl: full control.
- **Provider fine-tuning services** for some closed models through their platforms or cloud partners: check each provider's current offering.

# Part 4 - Data Preparation (25:00 - 35:00)

## Chat-format dataset (JSONL, one example per line)

```
{"messages": [
  {"role": "system", "content": "You are MVC's support assistant. Reply in 2-3 friendly sentences."},
  {"role": "user", "content": "My course video won't load."},
  {"role": "assistant", "content": "Sorry about that! Please refresh the page and check your connection. If it still fails, tell me your browser and I'll help further."}
]}
```

## Data quality rules

- **Quality over quantity:** 500 excellent examples beat 50,000 noisy ones.
- **Consistency:** the same kind of input should get the same kind of output.
- **Coverage:** include edge cases, rare categories, and examples of correct refusals or "I don't know".
- **Realism:** inputs should look like real production inputs (typos, mixed languages).
- **No leakage:** keep the test set separate and never train on it.
- **Clean:** remove duplicates, wrong labels, personal data.

## How many examples?

| Goal | Rough starting point |
|---|---|
| Style / format adjustment | 100-500 |
| Narrow classification / extraction | 500-5,000 |
| New complex skill / domain behavior | 5,000-50,000+ |

## Synthetic data

Use a strong model to **generate** training examples (inputs and/or outputs), then filter and review. This is how small models are often **distilled** from large ones. Always review samples by hand and check the model provider's terms on using outputs for training.

# Part 5 - Hands-on: SFT a Small Model (35:00 - 50:00)

We fine-tune a ~0.5B instruct model to answer in the "MVC tutor" style: short explanation, an analogy, and one practice question.

```
# Simplified from 3_Python_Programs/session_20_fine_tuning_basics/data/train.jsonl (16 examples) and 01_make_dataset_*.py
import json
examples = [
    ("What is overfitting?",
     "Overfitting is when a model memorizes training data instead of learning general patterns, "
     "so it fails on new data.\nAnalogy: a student who memorizes past papers but can't solve a new question.\n"
     "Practice: Your model has 99% train accuracy and 60% test accuracy. What's happening?"),
    ("What is an embedding?",
     "An embedding is a list of numbers that represents the meaning of text, so similar meanings get similar numbers.\n"
     "Analogy: GPS coordinates for words - nearby places, similar meanings.\n"
     "Practice: Why would 'car' and 'automobile' have close embeddings?"),
    # ... add 200+ more, generated with a strong model and reviewed by hand
]
with open("train.jsonl", "w") as f:
    for q, a in examples:
        f.write(json.dumps({"messages": [{"role": "user", "content": q},
                                         {"role": "assistant", "content": a}]}) + "\n")
```

```
# Simplified from 3_Python_Programs/session_20_fine_tuning_basics/02_sft_train.py
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

dataset = load_dataset("json", data_files="train.jsonl", split="train")
split = dataset.train_test_split(test_size=0.1, seed=42)

config = SFTConfig(
    output_dir="mvc-tutor-0.5b",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,        # effective batch size 16
    learning_rate=2e-5,                   # small LR for full fine-tuning
    lr_scheduler_type="cosine",
    warmup_steps=0.05,                   # below 1 = a fraction of the steps (5% warm-up)
    logging_steps=10,
    eval_strategy="epoch",
    bf16=True,                            # use fp16=True on older GPUs like the T4
    max_length=1024,
    assistant_only_loss=True,             # learn only from assistant replies, not user text
)

trainer = SFTTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", args=config,
                     train_dataset=split["train"], eval_dataset=split["test"])
trainer.train()
trainer.save_model("mvc-tutor-0.5b")
```

```
# Simplified from 3_Python_Programs/session_20_fine_tuning_basics/03_compare_base_vs_finetuned.py
from transformers import pipeline
q = [{"role": "user", "content": "What is gradient descent?"}]
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "mvc-tutor-0.5b"]:
    gen = pipeline("text-generation", model=name)
    print(f"\n=== {name} ===\n", gen(q, max_new_tokens=150)[0]["generated_text"][-1]["content"])
```

## What to show on camera

1. Training and validation loss in the logs: both should decrease. If validation loss rises while training loss falls, that's overfitting.
2. Base model answer vs fine-tuned answer: the fine-tuned one follows the 3-part MVC style without being told.

!! TRL argument names change between versions. Pin `trl` in requirements.txt and show the version on screen. Colab with a T4 GPU handles this 0.5B demo in minutes.

# Part 6 - Pitfalls & Evaluation (50:00 - 55:00)

| Pitfall | Symptom | Fix |
|---|---|---|
| Overfitting | Validation loss rises; model parrots training answers | Fewer epochs, more diverse data, lower LR |
| Catastrophic forgetting | Model loses general abilities | PEFT/LoRA, mix in general data, lower LR |
| Bad data | Model learns errors and inconsistencies | Audit data by hand; fix labels |
| Wrong chat template | Garbled outputs | Use the model's own tokenizer chat template |
| No baseline | Can't prove improvement | Compare against base model + best prompt on a held-out test set |
| Fine-tuning for facts | Model still hallucinates facts | Use RAG for knowledge |

## Evaluation checklist

- A held-out test set from the same distribution as production.
- Compare: base model with a good prompt vs fine-tuned model.
- Task metrics (accuracy, F1, format validity) plus LLM-judge or human ratings for style.
- Check general abilities and safety didn't regress.

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Fine-tuning changes model weights; it's best for behavior, style, format and efficiency.
- Try prompting first, RAG for knowledge, fine-tuning for behavior at scale.
- Data quality is everything: consistent, realistic, reviewed examples.
- Watch validation loss for overfitting; beware catastrophic forgetting.
- Always compare against a strong prompted baseline.

## Quiz

1. What's the difference between SFT and continued pretraining?
2. Why isn't fine-tuning a good way to add frequently changing facts?
3. What is catastrophic forgetting?
4. Validation loss rises while training loss keeps falling. What does that indicate?
5. What should you try before fine-tuning?

### Answers

1. SFT uses (prompt, response) pairs to teach behavior; continued pretraining uses raw domain text to teach domain language and knowledge.
2. Retraining is slow and costly, knowledge isn't recalled reliably, and there are no citations. RAG handles changing facts better.
3. The model losing previously learned general abilities after fine-tuning on narrow data.
4. Overfitting.
5. Better prompting (instructions, examples, stronger model), then RAG if knowledge is missing.

## Homework

1. Create 100 high-quality examples for a task you care about (use a strong model to draft, then review by hand).
2. Run the SFT script on Colab and compare base vs fine-tuned on 10 held-out questions.
3. Write down: for your capstone idea, would you use prompting, RAG, fine-tuning, or a mix? Why?

## Next session

> Session 21: LoRA and QLoRA, fine-tune a 7-8 billion parameter model on a single free GPU. The technique that democratized fine-tuning. See you on MVC!
