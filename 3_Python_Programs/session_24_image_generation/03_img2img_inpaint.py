"""
Session 24 - Part 5, Demo 3 - Image-to-image and inpainting (reuses the SDXL-Turbo weights).
  strength: 0 = keep original, 1 = ignore original
  inpainting: white area of the mask is regenerated

Run (GPU): python 03_img2img_inpaint.py    (run 01_text_to_image.py first)
"""
import pathlib
import torch
from diffusers import AutoPipelineForImage2Image, AutoPipelineForInpainting
from PIL import Image, ImageDraw

OUT = pathlib.Path(__file__).with_name("outputs")
if not (OUT / "tea_stall.png").exists():
    raise SystemExit("outputs/tea_stall.png not found - run 01_text_to_image.py first.")
# pick the best device: an NVIDIA GPU (cuda), an Apple GPU (mps), or the CPU (works, but very slow)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float32 if device == "cpu" else torch.float16       # half precision only on GPUs
init = Image.open(OUT / "tea_stall.png").convert("RGB").resize((512, 512))
i2i = AutoPipelineForImage2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=dtype).to(device)

for s in (0.3, 0.6, 0.9):
    i2i(prompt="the same scene at night with fairy lights", image=init, strength=s,
        num_inference_steps=4, guidance_scale=0.0).images[0].save(OUT / f"night_strength_{s}.png")

mask = Image.new("L", init.size, 0)
ImageDraw.Draw(mask).rectangle([150, 300, 360, 500], fill=255)            # region to repaint
inp = AutoPipelineForInpainting.from_pipe(i2i)
inp(prompt="a cute cat sitting on a wooden bench", image=init, mask_image=mask,
    num_inference_steps=4, guidance_scale=0.0, strength=0.99).images[0].save(OUT / "inpaint_cat.png")
print("Saved night_strength_*.png and inpaint_cat.png in", OUT)
