"""
Session 24 - Part 5, Demo 2 - Steps x guidance (CFG) grid with a FIXED seed.
Same seed = same starting noise, so differences come only from the settings.

Run (GPU): python 02_steps_guidance_grid.py      -> outputs/grid.png
"""
import pathlib
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)
# pick the best device: an NVIDIA GPU (cuda), an Apple GPU (mps), or the CPU (works, but very slow)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float32 if device == "cpu" else torch.float16       # half precision only on GPUs
pipe = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0",
                                                 torch_dtype=dtype, variant="fp16").to(device)
pipe.enable_attention_slicing()                              # lower memory use

prompt = "A robot teacher explaining neural networks on a chalkboard, watercolor illustration"
neg = "blurry, low quality, distorted text, extra limbs"     # what to steer AWAY from
images = []
for steps in (10, 30):
    for cfg in (3.0, 7.0, 12.0):
        g = torch.Generator(device).manual_seed(42)
        images.append(pipe(prompt, negative_prompt=neg, num_inference_steps=steps, guidance_scale=cfg,
                           generator=g, height=768, width=768).images[0])
        print(f"done steps={steps} cfg={cfg}")

w, h = images[0].size
grid = Image.new("RGB", (w * 3, h * 2))
for i, im in enumerate(images):
    grid.paste(im, ((i % 3) * w, (i // 3) * h))
grid.save(OUT / "grid.png")
print("Saved", OUT / "grid.png", "(rows: 10 / 30 steps, columns: CFG 3 / 7 / 12)")
