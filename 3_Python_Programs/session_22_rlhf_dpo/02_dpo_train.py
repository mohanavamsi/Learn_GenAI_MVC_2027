"""
Session 22 - Part 6 - DPO training with LoRA (TRL).

DPO raises the likelihood of 'chosen' vs 'rejected' relative to a frozen reference model.
beta = how far the model may move from the reference.
Watch: rewards/accuracies -> towards 1.0, rewards/margins -> growing.

Run (GPU / Colab): python 02_dpo_train.py
Data: data/prefs.jsonl - 8 sample pairs are included, so this runs right away.
      01_make_preferences_*.py replaces them with AI-judged pairs (it overwrites the file).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer
from common.config import data_path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
data = load_dataset("json", data_files=str(data_path(__file__, "prefs.jsonl")), split="train")
# For a bigger public dataset: load_dataset("trl-lib/ultrafeedback_binarized", split="train[:2000]")

args = DPOConfig(output_dir="outputs/mvc-dpo", beta=0.1, learning_rate=5e-6, num_train_epochs=3,
                 per_device_train_batch_size=2, gradient_accumulation_steps=4, logging_steps=1,
                 bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                 fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),   # e.g. Colab T4 GPU
                 report_to="none")
trainer = DPOTrainer(model=MODEL, args=args, train_dataset=data,
                     peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
trainer.train()
trainer.save_model("outputs/mvc-dpo")
