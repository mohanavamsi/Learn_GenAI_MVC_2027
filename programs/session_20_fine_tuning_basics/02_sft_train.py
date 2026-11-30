"""
Session 20 - Part 5 - Supervised fine-tuning (SFT) of a small model with Hugging Face TRL.

Base: Qwen2.5-0.5B-Instruct (small enough for a free Colab T4 GPU).
Watch train AND eval loss: if eval loss rises while train loss falls -> overfitting.

Run (GPU / Colab recommended): python 02_sft_train.py
Needs: data/train.jsonl (from 01_make_dataset_*.py, or the sample file provided)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from common.config import data_path

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
dataset = load_dataset("json", data_files=str(data_path(__file__, "train.jsonl")), split="train")
split = dataset.train_test_split(test_size=0.1, seed=42)          # hold out data for evaluation

config = SFTConfig(
    output_dir="outputs/mvc-tutor-0.5b",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,       # effective batch size 16
    learning_rate=2e-5,                  # small LR for FULL fine-tuning
    lr_scheduler_type="cosine",
    warmup_steps=0.05,                   # a value below 1 means "warm up for the first 5% of the steps"
    logging_steps=5,
    eval_strategy="epoch",
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),   # e.g. T4 GPU
    max_length=1024,
    assistant_only_loss=True,            # learn from the assistant replies, not the user text
    report_to="none",
)
trainer = SFTTrainer(model=BASE, args=config, train_dataset=split["train"], eval_dataset=split["test"])
trainer.train()
trainer.save_model("outputs/mvc-tutor-0.5b")
print("Saved to outputs/mvc-tutor-0.5b")
