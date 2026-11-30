"""
Session 21 - Part 5 - QLoRA fine-tune of a 7B model on ONE GPU (Colab T4 16 GB works).

  * base model loaded in 4-bit NF4 (frozen)
  * LoRA adapters (r=16) on all linear layers are the only trainable weights
  * paged 8-bit AdamW + gradient checkpointing to save memory
Task: turn messy customer messages into a JSON support ticket (data/tickets.jsonl).

Run (GPU): python 02_qlora_train.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer
from common.config import data_path

BASE = "Qwen/Qwen2.5-7B-Instruct"    # smaller test: "Qwen/Qwen2.5-1.5B-Instruct"
bf16 = torch.cuda.is_bf16_supported()

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)                       # makes 4-bit training stable

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
data = load_dataset("json", data_files=str(data_path(__file__, "tickets.jsonl")), split="train").train_test_split(0.1, seed=0)

args = SFTConfig(output_dir="outputs/ticket-lora", num_train_epochs=2, per_device_train_batch_size=2,
                 gradient_accumulation_steps=8, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.03,   # below 1 = a fraction of the steps
                 logging_steps=5, eval_strategy="epoch", bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
                 optim="paged_adamw_8bit", max_length=512, report_to="none")
trainer = SFTTrainer(model=model, args=args, peft_config=lora, processing_class=tok,
                     train_dataset=data["train"], eval_dataset=data["test"])
trainer.model.print_trainable_parameters()          # e.g. "trainable params: 40M || all params: 7.6B || 0.53%"
trainer.train()
trainer.save_model("outputs/ticket-lora")           # only the adapter: tens of MB
