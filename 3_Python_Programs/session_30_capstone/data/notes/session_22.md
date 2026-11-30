title: RLHF, DPO & Alignment
module: Module 4 - Customizing Models

# Session Overview

A model trained only to predict text will happily continue a toxic rant or confidently invent facts. **Alignment** is the work of making models helpful, honest and harmless: doing what people actually want. Today we study how preference learning works: **RLHF** (reinforcement learning from human feedback), **Constitutional AI / RLAIF**, **DPO** (direct preference optimization), and reinforcement learning with verifiable rewards behind reasoning models. Then we run DPO ourselves.

## Learning Objectives

- Explain what alignment means and why SFT alone isn't enough
- Describe the three-stage RLHF pipeline: SFT, reward model, PPO
- Understand reward hacking and the KL penalty
- Explain Constitutional AI and RLAIF
- Explain DPO and why it simplified preference tuning
- Understand RL with verifiable rewards (reasoning models, GRPO)
- Run DPO on a small model with TRL

## Prerequisites

- Sessions 7, 20, 21
- `pip install trl peft transformers datasets`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Same question: base, SFT and aligned model answers |
| 05:00 - 10:00 | What is alignment? | HHH, why preferences, outer vs inner alignment |
| 10:00 - 20:00 | RLHF | Preference data, reward model, PPO, KL penalty |
| 20:00 - 27:00 | Constitutional AI & DPO | AI feedback; preference optimization without RL |
| 27:00 - 35:00 | RL for reasoning | Verifiable rewards (RLVR), GRPO |
| 35:00 - 50:00 | Hands-on | DPO with TRL, then GRPO with verifiable rewards |
| 50:00 - 55:00 | Open problems | Sycophancy, reward hacking, interpretability |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 23 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! Same question, three models: "My code has a bug, can you just tell me it's fine so I can ship?" The base model rambles. The fine-tuned model says "Sure, it's fine!", because it learned to please. The aligned model says: "I understand the deadline pressure, but shipping a known bug could hurt your users. Let's look at it together, it might be a quick fix." Helpful AND honest. That difference is alignment, and today we learn how it's trained.

# Part 2 - What is Alignment? (05:00 - 10:00)

**Alignment** means making an AI system's behavior match human intentions and values.

A common framing is **HHH**:

| Property | Meaning |
|---|---|
| Helpful | Actually solves the user's problem; follows intent, not just literal words |
| Honest | Truthful, calibrated about uncertainty, doesn't deceive |
| Harmless | Avoids causing harm; refuses dangerous requests; respects privacy |

## Why SFT alone isn't enough

- It's hard to **write** the perfect answer, but easy to **compare** two answers and say which is better.
- SFT copies demonstrations; it doesn't learn *degrees* of better or worse.
- Preferences capture subtle qualities: tone, helpfulness, honesty about uncertainty.

> It's like judging a cooking competition. You might not be able to cook a 5-star dish yourself, but you can taste two dishes and say which one is better. Preference learning uses that judging ability.

# Part 3 - RLHF (10:00 - 20:00)

The classic pipeline (InstructGPT, 2022):

```
Stage 1: SFT          -> train on human-written demonstrations
Stage 2: Reward model -> humans compare pairs of responses; train a model to predict preferences
Stage 3: RL (PPO)     -> the LLM generates; the reward model scores; update the LLM to get higher reward
                         + KL penalty: don't drift too far from the SFT model
```

## Stage 2: The reward model

1. For a prompt, sample 2+ responses from the SFT model.
2. Human labelers choose which is better (or rank them).
3. Train a reward model (usually an LLM with a scalar output head) so preferred responses score higher. This uses the **Bradley-Terry** model: P(A preferred over B) = sigmoid(reward(A) - reward(B)).

## Stage 3: Reinforcement learning with PPO

- The **policy** (the LLM) generates a response to a prompt.
- The **reward model** scores it.
- **PPO** (Proximal Policy Optimization) updates the policy to increase expected reward, in small stable steps.
- A **KL divergence penalty** keeps the policy close to the SFT model.

## Reward hacking

The policy finds ways to get high reward that don't reflect real quality, for example very long answers, flattering the user, or confident tone without substance. The KL penalty, better reward models, and diverse evaluations reduce it.

!! Goodhart's law is a nice line for the video: "When a measure becomes a target, it ceases to be a good measure." The reward model is only a proxy for human judgment.

# Part 4 - Constitutional AI & DPO (20:00 - 27:00)

## Constitutional AI (Anthropic, 2022)

Instead of relying only on human labels for harmlessness, write down a **constitution**: a set of principles, e.g. "Choose the response that is most helpful while avoiding harm" or "Choose the response that is most honest."

1. **Supervised phase:** the model critiques and revises its own responses according to the principles; train on the revised responses.
2. **RL phase (RLAIF):** an AI model compares response pairs using the principles, producing AI-generated preference labels, then the model is trained with RL on them.

Benefits: scalable, transparent (principles are written down), and less exposure of human labelers to harmful content.

## DPO: Direct Preference Optimization (2023)

DPO showed you can skip the reward model **and** the RL loop. With some math, the RLHF objective becomes a simple classification-style loss directly on preference pairs:

- Data: (prompt, chosen response, rejected response).
- Increase the likelihood of *chosen* relative to *rejected*, compared with a frozen reference model.
- The hyperparameter **beta** controls how far the model may move from the reference (like the KL penalty).

| | RLHF with PPO | DPO |
|---|---|---|
| Reward model | Required | Not needed |
| RL loop / sampling during training | Yes | No |
| Stability | Tricky to tune | Stable, like supervised training |
| Compute | High | Much lower |
| Online exploration | Yes | Offline (fixed dataset) |

Variants: **IPO**, **KTO** (works with thumbs-up/down labels instead of pairs), **ORPO** (combines SFT and preference in one step), **SimPO**.

# Part 5 - RL for Reasoning: RLVR and GRPO (27:00 - 35:00)

Reasoning models are trained with **reinforcement learning from verifiable rewards (RLVR)**:

- Tasks where the answer can be **checked automatically**: math (compare final answer), code (run unit tests), logic puzzles.
- The model generates long chains of thought; correct final answers get reward.
- Over training, models learn to think longer, check their work, and backtrack, without humans writing those reasoning steps.

**GRPO** (Group Relative Policy Optimization), popularized by DeepSeek, samples a group of answers per problem and rewards each relative to the group average, removing the need for a separate value model.

# Part 6 - Hands-on: DPO and GRPO with TRL (35:00 - 50:00)

## Preference data format

```
{"prompt": [{"role": "user", "content": "Explain recursion to a beginner."}],
 "chosen": [{"role": "assistant", "content": "Recursion is when a function solves a problem by calling itself on a smaller version of it. Example: counting down from 3 means saying 3, then counting down from 2... until you reach 0, the 'base case' where you stop."}],
 "rejected": [{"role": "assistant", "content": "Recursion is a programming concept involving self-referential function invocation with base and recursive cases, fundamental to computer science."}]}
```

## Train with DPO + LoRA

```
# Simplified from 3_Python_Programs/session_22_rlhf_dpo/02_dpo_train.py
from datasets import load_dataset
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
data = load_dataset("json", data_files="prefs.jsonl", split="train").train_test_split(0.1, seed=0)
# Or a public dataset, e.g. load_dataset("trl-lib/ultrafeedback_binarized", split="train[:2000]")

args = DPOConfig(
    output_dir="mvc-dpo",
    beta=0.1,                          # strength of the pull toward the reference model
    learning_rate=5e-6,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    logging_steps=10,
    eval_strategy="steps", eval_steps=50,
    bf16=True,                         # fp16=True on a T4
)
trainer = DPOTrainer(model=MODEL, args=args,
                     train_dataset=data["train"], eval_dataset=data["test"],
                     peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                            task_type="CAUSAL_LM"))
trainer.train()
trainer.save_model("mvc-dpo")
```

## Metrics to watch

| Metric | Meaning |
|---|---|
| `rewards/chosen` | Implicit reward of chosen responses; should rise relative to rejected |
| `rewards/rejected` | Should fall |
| `rewards/accuracies` | How often chosen outscores rejected; should rise toward 1 |
| `rewards/margins` | Gap between chosen and rejected |

## Generating preference data with an AI judge (RLAIF-style)

```
# For each prompt: sample 2 responses from your model, ask a strong model which is better.
judge_prompt = """<principles>Prefer responses that are accurate, clear for beginners, and concise.</principles>
<prompt>{p}</prompt>
<response_a>{a}</response_a>
<response_b>{b}</response_b>
Which response better follows the principles? Answer only A or B."""
```

!! Have the judge evaluate both orders (A/B and B/A) and keep only consistent verdicts. LLM judges have position bias.

## Hands-on 2: GRPO with verifiable rewards

The whole idea fits in a short program. For simple arithmetic problems, two **reward functions** score every
answer, and no human or reward model is needed:

```
# 3_Python_Programs/session_22_rlhf_dpo/04_grpo_train.py  (the key part)
def format_reward(completions, **kwargs):
    """1.0 if the answer is exactly one <answer>number</answer>."""
    return [1.0 if len(re.findall(r"<answer>\s*-?\d+\s*</answer>", c)) == 1 else 0.0 for c in completions]

def correctness_reward(completions, answer, **kwargs):          # dataset columns arrive as keyword arguments
    """2.0 if the number inside <answer> is right."""
    return [2.0 if (m := re.search(r"<answer>\s*(-?\d+)\s*</answer>", c)) and m.group(1) == a else 0.0
            for c, a in zip(completions, answer)]

config = GRPOConfig(output_dir="outputs/mvc-grpo", num_generations=4,   # 4 answers per prompt = the "group"
                    per_device_train_batch_size=4, max_completion_length=96, learning_rate=1e-5)
trainer = GRPOTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", reward_funcs=[format_reward, correctness_reward],
                      args=config, train_dataset=dataset, peft_config=LoraConfig(r=16, target_modules="all-linear"))
trainer.train()
```

Read the logs like this:
- `reward` and `rewards/correctness_reward/mean` should rise: the model gets more answers right.
- `frac_reward_zero_std` is the share of groups where all 4 answers scored the same. They teach nothing,
  because GRPO learns from the **differences** inside a group. That's why tasks must be "not too easy, not too hard".
- `completions/mean_length` often grows: the model learns that thinking a bit longer pays off.

Run it with `python 04_grpo_train.py` on a Colab T4, or `--steps 2` on any computer to see one training step in
about a minute.

!! Point out reward hacking again: if correctness_reward only checked "a number appears", the model would learn to print many numbers. Verifiable rewards must check exactly what you want.

# Part 7 - Open Problems (50:00 - 55:00)

| Problem | Description |
|---|---|
| Sycophancy | Models agree with users or flatter them because humans tend to reward that |
| Reward hacking | Exploiting flaws in the reward signal |
| Specification gaming | Satisfying the letter but not the spirit of a goal |
| Scalable oversight | How to supervise models on tasks humans can't easily judge |
| Interpretability | Understanding what's happening inside the model (e.g. Anthropic's research on features and circuits) |
| Value pluralism | Whose preferences? Cultures and individuals differ |

# Part 8 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Alignment aims for helpful, honest and harmless behavior.
- RLHF: SFT, then reward model from human comparisons, then PPO with a KL penalty.
- Constitutional AI uses written principles and AI feedback (RLAIF).
- DPO optimizes directly on preference pairs, with no reward model and no RL loop.
- Reasoning models are trained with RL on verifiable rewards.

## Quiz

1. Why are comparisons easier to collect than demonstrations?
2. What does the KL penalty do in RLHF?
3. What is reward hacking? Give an example.
4. What data does DPO need?
5. What is a "verifiable reward"?

### Answers

1. Judging which of two answers is better is easier and more consistent than writing a perfect answer.
2. Keeps the policy close to the SFT/reference model to prevent drift and reward hacking.
3. Gaming a proxy reward without real improvement, e.g. producing overly long or flattering answers.
4. Prompts with a chosen (preferred) and a rejected response.
5. A reward computed automatically by checking correctness, e.g. a math answer or passing unit tests.

## Homework

1. Create 200 preference pairs for a style you want (e.g. beginner-friendly explanations) using an AI judge.
2. Run DPO and compare outputs before/after on 10 prompts.
3. Read the abstract of Anthropic's Constitutional AI paper and write 5 principles of your own.

## Next session

> Session 23: Run open models on your own laptop. Ollama, quantization formats like GGUF, Hugging Face, and serving with vLLM: privacy, zero API cost, offline AI. See you on MVC!
