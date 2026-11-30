# Session 21 – LoRA and QLoRA (Programs)

> **Level:** 🔴 Advanced · **API key:** not needed · **GPU:** YES, NVIDIA (free Google Colab T4 works)

**Needs an NVIDIA GPU.** A Colab T4 is enough for 7B QLoRA. Run `pip install -r requirements-gpu.txt`; `bitsandbytes` is Linux/Colab only.

| # | Program | GPU? | What you'll learn |
|---|---|---|---|
| 1 | `01_memory_math.py` | No | 16 bytes/param for full FT; LoRA trains under 1% of the weights |
| 2 | `02_qlora_train.py` | Yes | 4-bit NF4 base + LoRA r=16; paged optimizer; trainable parameter count |
| 3 | `03_infer_and_merge.py` | Yes | Use the adapter; merge into a 16-bit base; share on Hugging Face |

`data/tickets.jsonl` has 10 examples to show the format. Use 300+ for real results. Tip: Unsloth's Colab notebooks train about 2x faster.
