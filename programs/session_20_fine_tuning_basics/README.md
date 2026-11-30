# Session 20 – Fine-tuning Fundamentals (Programs)

> **Level:** 🔴 Advanced · **API key:** only for program 1 · **GPU:** YES for training (free Google Colab T4 works) · **Gemini free-tier requests:** ~18

**Training needs a GPU.** Use Google Colab: Runtime > Change runtime type > T4 GPU, then `pip install -r requirements-gpu.txt`. A CPU will be very slow.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_make_dataset_*.py` | Synthetic data from a strong model; review it by hand; quality over quantity |
| 2 | `02_sft_train.py` | SFT with TRL; train vs eval loss; assistant-only loss |
| 3 | `03_compare_base_vs_finetuned.py` | The fine-tuned model follows the style without instructions |

`data/train.jsonl` holds 16 hand-checked examples so the demo runs immediately. Use hundreds for real projects.
Note: `01_make_dataset_*.py` **overwrites** `data/train.jsonl`, so copy the sample file first if you want to keep it.
`exercises/solutions/homework_100_examples.py` validates a dataset (format, empty answers, duplicates).
