title: Image Generation - GANs, VAEs & Diffusion Models
module: Module 5 - Beyond Text

# Session Overview

Text-to-image models turned "a cat astronaut painted in Van Gogh style" into a picture in seconds. Today we explore the three model families behind image generation: **GANs**, **VAEs** and **diffusion models**. We learn how latent diffusion powers Stable Diffusion, how text conditions an image, and how to generate and edit images in Python with Hugging Face Diffusers.

## Learning Objectives

- Explain in a few sentences why GANs and VAEs gave way to diffusion (and where VAEs still live)
- Explain diffusion: forward noising and learned reverse denoising
- Understand latent diffusion, text conditioning (CLIP) and classifier-free guidance
- Explain diffusion transformers (DiT), flow matching and native multimodal image models
- Generate images with Diffusers; control steps, guidance, seeds, negative prompts
- Know image-to-image, inpainting, ControlNet and LoRA for images
- Discuss ethics: copyright, deepfakes, watermarking

## Prerequisites

- Sessions 3, 6
- GPU recommended (Colab T4 works); `pip install diffusers transformers accelerate torch`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Same prompt across 10 years of image models |
| 05:00 - 10:00 | Before diffusion | GANs and VAEs in 5 minutes: why diffusion won |
| 10:00 - 25:00 | Diffusion | Noising, denoising, latent diffusion, text conditioning, CFG |
| 25:00 - 32:00 | Modern image models | Diffusion transformers, flow matching, image APIs |
| 32:00 - 50:00 | Hands-on | Text-to-image, img2img, inpainting with Diffusers |
| 50:00 - 55:00 | Ethics & landscape | Tools, copyright, deepfakes, provenance |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 25 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome to Module 5 on MVC! In 2014, AI-generated faces were blurry, grayscale smudges. By 2018, GANs made faces you couldn't tell from real photos, but only faces. In 2022, diffusion models could draw ANYTHING you described in words. Today we'll understand all three generations of image models and generate our own images in Python.

# Part 2 - Before Diffusion: GANs and VAEs in 5 Minutes (05:00 - 10:00)

Two older families explain why diffusion won, and one of them still lives inside Stable Diffusion.

```
GAN:  random noise --> [GENERATOR] --> fake image --> [DISCRIMINATOR] --> "real or fake?"   (two networks compete)
VAE:  image --> [ENCODER] --> small latent vector --> [DECODER] --> image                  (compress, then rebuild)
```

| | GANs (2014) | VAEs (2013) |
|---|---|---|
| Idea | A counterfeiter (generator) vs a detective (discriminator) | Compress an image to a small "latent" vector, then decode it |
| Strength | Very sharp images, one fast step (StyleGAN faces) | A smooth latent space you can sample and blend |
| Weakness | Unstable training, **mode collapse** (little variety), hard to steer with text | Blurry images on their own |
| Today | Mostly historical; survives as an extra "adversarial" loss | **Inside Stable Diffusion**: its encoder/decoder is the latent space diffusion works in |

> GANs taught us that generators can be sharp, VAEs taught us to work in a small latent space, and diffusion combined stable training with high quality. Let's see how.

# Part 3 - Diffusion Models (10:00 - 25:00)

## The core idea

1. **Forward process (fixed):** gradually add Gaussian noise to an image over many steps until it's pure noise.
2. **Reverse process (learned):** train a neural network to **predict the noise** at each step, so it can be removed.
3. **Generation:** start from pure random noise and repeatedly denoise, and an image emerges.

```
Training:   clean image --(+noise)--> noisy image  ;  network learns to predict the added noise
Generation: pure noise --> denoise --> denoise --> ... (20-50 steps) --> clean new image
```

> Like a sculptor who sees a statue inside a block of marble and removes everything that isn't the statue. The model looks at noise and asks "what noise should I remove to make this look more like a real image?", step by step.

## Latent diffusion (Stable Diffusion)

Diffusing in full pixel space (e.g. 1024x1024x3) is expensive. **Latent diffusion** runs diffusion in the VAE's compressed latent space (e.g. 128x128x4), which is far cheaper.

```
Text prompt --> [TEXT ENCODER (CLIP/T5)] --> text embeddings
                                                   |  (cross-attention)
random latent noise --> [DENOISER: U-Net or Diffusion Transformer] x N steps --> clean latent
                                                                                    |
                                                                         [VAE DECODER] --> image
```

| Component | Role |
|---|---|
| Text encoder (CLIP, T5) | Turns the prompt into embeddings |
| Denoiser (U-Net, or DiT in newer models) | Predicts noise, guided by text via cross-attention |
| Scheduler / sampler | Decides how much noise to remove per step (DDIM, Euler, DPM++) |
| VAE decoder | Turns the final latent into pixels |

## CLIP: connecting text and images

CLIP was trained on hundreds of millions of image-caption pairs with **contrastive learning** (Session 13) so matching images and texts get similar embeddings. That shared space lets text steer image generation.

## Classifier-free guidance (CFG)

At each step the model predicts noise twice: with the prompt and without it. The final prediction exaggerates the difference:

```
noise = noise_uncond + guidance_scale * (noise_text - noise_uncond)
```

- Low guidance (1-3): creative, may ignore the prompt.
- Medium (5-8): balanced, the usual default.
- High (12+): follows the prompt rigidly; images can become oversaturated.

**Negative prompts** replace the "unconditional" prediction with things to avoid ("blurry, extra fingers").

# Part 4 - Modern Image Models: DiT, Flow Matching and Image APIs (25:00 - 32:00)

## From U-Nets to Diffusion Transformers (DiT)

The first diffusion models denoised with a **U-Net** (a convolutional network). Newer models use a **Transformer**
instead: the noisy latent image is cut into patches that become tokens, exactly like words in an LLM (Session 6).
Transformers scale better with data and compute, so image quality and prompt following improved quickly.

## Flow matching: a straighter road from noise to image

Classic diffusion learns to remove a little noise at a time, along a curved path that needs many steps.
**Flow matching** (rectified flow) learns a *straight* path from noise to the image, so fewer steps give good results.
Stable Diffusion 3 and FLUX are DiT + flow-matching models. Distilled "turbo" models go further: 1-4 steps.

| Generation | Network | Training idea | Steps | Examples |
|---|---|---|---|---|
| Latent diffusion | U-Net | denoising | 20-50 | Stable Diffusion 1.5, SDXL |
| Diffusion transformers | Transformer (DiT) | flow matching | 20-30 | Stable Diffusion 3, FLUX |
| Distilled | either | learn to skip steps | 1-4 | SDXL-Turbo (our demo), FLUX-schnell |

## Native multimodal image models

Some of the newest image generators are part of the LLM itself: the same model that chats can draw and edit
images from a conversation ("make the background night-time"). `gpt-image-1` and Gemini's image models work this
way, through an API with no GPU (`04_image_api_*.py`). They follow complex instructions and render text in images
much better, but you can't run them locally or fine-tune them freely.

!! A quick rule for learners: open models + Diffusers when you need control, privacy or fine-tuning (LoRA); image APIs when you need the best instruction-following with no GPU.

# Part 5 - Hands-on (32:00 - 50:00)

## Demo 1: Text-to-image

```
# Simplified from 3_Python_Programs/session_24_image_generation/01_text_to_image.py
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to("cuda")

prompt = "A cozy Indian tea stall at sunrise, cinematic lighting, highly detailed, 35mm photo"
img = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0).images[0]   # turbo: few steps, no CFG
img.save("tea_stall.png")
```

## Demo 2: Control steps, guidance, seed, negative prompt

```
# Simplified from 3_Python_Programs/session_24_image_generation/02_steps_guidance_grid.py
import torch
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.enable_attention_slicing()            # lower memory use

prompt = "A robot teacher explaining neural networks on a chalkboard, watercolor illustration"
neg = "blurry, low quality, distorted text, extra limbs"

for steps in [10, 30]:
    for cfg in [3.0, 7.0, 12.0]:
        g = torch.Generator("cuda").manual_seed(42)       # same seed = same starting noise
        img = pipe(prompt, negative_prompt=neg, num_inference_steps=steps,
                   guidance_scale=cfg, generator=g).images[0]
        img.save(f"robot_s{steps}_cfg{cfg}.png")
```

Arrange the six images in a grid on screen to show the effect of steps and guidance with a fixed seed.

## Demo 3: Image-to-image and inpainting

```
from diffusers import AutoPipelineForImage2Image, AutoPipelineForInpainting
from diffusers.utils import load_image

init = load_image("tea_stall.png").resize((1024, 1024))
i2i = AutoPipelineForImage2Image.from_pipe(pipe)
i2i(prompt="the same scene at night with fairy lights", image=init, strength=0.6).images[0].save("night.png")
# strength: 0 = keep original, 1 = ignore original

mask = load_image("mask.png")            # white = area to regenerate
inp = AutoPipelineForInpainting.from_pipe(pipe)
inp(prompt="a cute cat sitting on the bench", image=init, mask_image=mask).images[0].save("cat.png")
```

## Beyond basics

- **ControlNet:** guide composition with edges, depth maps or human poses.
- **LoRA for images:** fine-tune a style or a specific subject with 10-30 images (DreamBooth-style).
- **IP-Adapter:** use a reference image as a style or subject prompt.

!! No GPU? Use free Hugging Face Spaces demos or Colab. Also show an API option (several providers offer image generation APIs) for viewers who want to integrate images into apps without hardware.

# Part 6 - Ethics & Landscape (50:00 - 55:00)

## The landscape

| Type | Examples |
|---|---|
| Closed services | Midjourney, DALL-E / GPT image generation, Google Imagen, Adobe Firefly |
| Open models | Stable Diffusion family, FLUX |
| Video | Sora, Veo, Runway, Kling, open video models |

## Ethical issues

| Issue | Discussion |
|---|---|
| Copyright & training data | Models trained on scraped images; ongoing lawsuits and policy debates; some models train on licensed data only |
| Artist styles | Imitating living artists' styles raises fairness concerns |
| Deepfakes & misinformation | Realistic fake images of real people and events |
| Non-consensual imagery | Serious harm; illegal in many jurisdictions; must be prevented |
| Bias | Stereotyped depictions (e.g. who appears as a "CEO" or "nurse") |
| Provenance | Watermarking (e.g. SynthID) and C2PA content credentials help identify AI images |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- GANs: generator vs discriminator; sharp but unstable, prone to mode collapse.
- VAEs: smooth latent space; key compression component of latent diffusion.
- Diffusion: learn to remove noise; generate by denoising random noise.
- Stable Diffusion = text encoder + denoiser in latent space + VAE decoder.
- CFG controls prompt adherence; seeds give reproducibility.

## Quiz

1. What are the two networks in a GAN and their goals?
2. What is mode collapse?
3. What does a diffusion model learn to predict during training?
4. Why is latent diffusion more efficient than pixel diffusion?
5. What happens when guidance scale is set very high?

### Answers

1. Generator creates fakes to fool; discriminator classifies real vs fake.
2. The generator produces only a few kinds of outputs, losing diversity.
3. The noise that was added to an image at a given step.
4. It runs in a much smaller compressed latent space instead of full-resolution pixels.
5. The image follows the prompt very rigidly and may look oversaturated or distorted.

## Homework

1. Generate a 3x3 grid varying steps and guidance with a fixed seed; post your favorite.
2. Try img2img with strength 0.3, 0.6 and 0.9 on the same photo.
3. Write down three responsible-use rules you'd follow when publishing AI images.

## Next session

> Session 25: Multimodal AI. Models that see, hear and speak: vision-language models, speech-to-text, text-to-speech, and video understanding and generation. See you on MVC!
