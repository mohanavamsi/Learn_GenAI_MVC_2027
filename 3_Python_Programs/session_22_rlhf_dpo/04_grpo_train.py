"""
Session 22 - New in 2027 - GRPO with verifiable rewards (RLVR): how reasoning models are trained.

DPO (02_dpo_train.py) learns from preference PAIRS that someone had to judge.
GRPO learns from REWARDS that code can check automatically - no human labels, no reward model:
  1. for each prompt the model writes several answers (a "group", here 4)
  2. reward functions score every answer (is the math right? is the format right?)
  3. answers better than their group's average are made more likely, worse ones less likely
This "reinforcement learning with verifiable rewards" is how 2025-27 reasoning models learned maths and code.

Task: small arithmetic problems; the answer must be a number inside <answer></answer>.

Run (GPU / Colab T4, a few minutes):   python 04_grpo_train.py
Quick test on any computer (CPU, about 1 minute):   python 04_grpo_train.py --steps 2
Watch the logs: "reward" (and rewards/format_reward, rewards/correctness_reward) should rise over the steps.
"frac_reward_zero_std" = share of groups where all 4 answers scored the same - nothing to learn from those.
"""
import argparse
import random
import re

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=60, help="training steps (60 on a GPU; 2 for a quick CPU test)")
STEPS = parser.parse_args().steps
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# STEP 1: prompts with answers that code can CHECK (the "verifiable" part)
random.seed(0)
rows = []
for _ in range(400):
    a, b = random.randint(10, 99), random.randint(10, 99)
    op = random.choice(["+", "-", "*"])
    rows.append({"prompt": f"What is {a} {op} {b}? Think briefly, then give only the final number inside <answer></answer>.",
                 "answer": str(eval(f"{a}{op}{b}"))})          # safe: we built this expression ourselves
dataset = Dataset.from_list(rows)


# STEP 2: reward functions - each returns one score per generated answer
def format_reward(completions, **kwargs):
    """1.0 if the answer is exactly one <answer>number</answer>, else 0."""
    return [1.0 if len(re.findall(r"<answer>\s*-?\d+\s*</answer>", c)) == 1 else 0.0 for c in completions]


def correctness_reward(completions, answer, **kwargs):
    """2.0 if the number inside <answer> is right (dataset columns like 'answer' arrive as keyword arguments)."""
    scores = []
    for c, expected in zip(completions, answer):
        found = re.search(r"<answer>\s*(-?\d+)\s*</answer>", c)
        scores.append(2.0 if found and found.group(1) == expected else 0.0)
    return scores


# STEP 3: GRPO settings - 4 answers per prompt, short answers, LoRA to fit a free GPU
gpu = torch.cuda.is_available()
config = GRPOConfig(
    output_dir="outputs/mvc-grpo",
    max_steps=STEPS,
    num_generations=4,                   # the "group": 4 answers per prompt are compared with each other
    per_device_train_batch_size=4,       # must be a multiple of num_generations
    max_completion_length=96,
    learning_rate=1e-5,
    logging_steps=1,
    bf16=gpu and torch.cuda.is_bf16_supported(),
    fp16=gpu and not torch.cuda.is_bf16_supported(),       # e.g. Colab T4 GPU
    report_to="none",
)
trainer = GRPOTrainer(model=MODEL, reward_funcs=[format_reward, correctness_reward], args=config,
                      train_dataset=dataset,
                      peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))

# STEP 4: train, then save the LoRA adapter
trainer.train()
trainer.save_model("outputs/mvc-grpo")
print("Saved the LoRA adapter to outputs/mvc-grpo. Compare its answers with the base model's!")
