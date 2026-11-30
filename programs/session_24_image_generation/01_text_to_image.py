"""
Session 24 - Part 5, Demo 1 - Text-to-image with SDXL-Turbo (few steps, very fast).
Turbo models are distilled: 1-4 steps and guidance_scale=0.

Run (GPU / Colab): python 01_text_to_image.py      -> outputs/tea_stall.png
"""
import pathlib
import torch
from diffusers import AutoPipelineForText2Image

OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo",
                                                 torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)

prompt = "A cozy Indian tea stall at sunrise, cinematic lighting, highly detailed, 35mm photo"
img = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
img.save(OUT / "tea_stall.png")
print("Saved", OUT / "tea_stall.png")
