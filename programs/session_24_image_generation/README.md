# Session 24 – Image Generation (Programs)

> **Level:** 🟡 Intermediate · **API key:** only for program 4 (image APIs usually need billing) · **GPU:** YES for programs 1-3 (or Google Colab)

**Programs 1–3 need an NVIDIA GPU.** Use Colab with a T4 and `pip install diffusers transformers accelerate`. Program 4 uses an API instead, so it needs no GPU
(image APIs usually need billing enabled; set the model names in `.env`: `OPENAI_IMAGE_MODEL`, `GEMINI_IMAGE_MODEL`).

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_text_to_image.py` | Turbo models: 4 steps, no CFG |
| 2 | `02_steps_guidance_grid.py` | Steps vs guidance with a fixed seed; negative prompts |
| 3 | `03_img2img_inpaint.py` | The strength setting; masks for inpainting |
| 4 | `04_image_api_*.py` | Image generation via APIs with no GPU (model names change often; check the docs) |

Images are saved to `outputs/`.
