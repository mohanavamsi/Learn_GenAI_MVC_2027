# Session 22 – RLHF, DPO and Alignment (Programs)

> **Level:** 🔴 Advanced · **API key:** only for program 1 · **GPU:** YES for training (free Google Colab T4 works) · **Gemini free-tier requests:** ~24

| # | Program | GPU? | What you'll learn |
|---|---|---|---|
| 1 | `03_bradley_terry.py` | No | How reward models turn score gaps into preference probabilities |
| 2 | `01_make_preferences_*.py` | No (API) | An AI judge (RLAIF) checks both orders to remove position bias |
| 3 | `02_dpo_train.py` | Yes | DPO + LoRA; beta; reward accuracy and margins. 8 sample pairs are included in `data/prefs.jsonl` |
| 4 | `04_grpo_train.py` | GPU (CPU for a 2-step test) | 🆕 GRPO with verifiable rewards (RLVR): how reasoning models learn maths without human labels |
