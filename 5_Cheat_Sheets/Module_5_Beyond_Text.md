# Module 5 Cheat Sheet: Beyond Text (Sessions 24-26)

## Image generation (Session 24)

| Family | Idea |
|---|---|
| GAN | a generator vs a critic, trained against each other |
| VAE | compress to a small latent space, then decode new samples |
| **Diffusion** | learn to remove noise step by step; today's standard |
| DiT + flow matching | a Transformer denoiser and a straight noise-to-image path: fewer steps (SD3, FLUX) |

| Setting | Effect |
|---|---|
| Steps | more = more detail, slower (Turbo models: 1-4) |
| Guidance (CFG) | how strictly the image follows the prompt (about 5-8 is typical; 0 for Turbo) |
| Seed | same seed + same settings = same image |
| Negative prompt | what to steer away from ("blurry, extra fingers") |
| img2img strength | 0 = keep the original, 1 = ignore it |
| Inpainting mask | the white area is regenerated |

No GPU? Use the APIs: `04_image_api_openai.py` / `04_image_api_gemini.py` (usually paid).

## Multimodal (Session 25)

| Input | How |
|---|---|
| Image / PDF | send bytes as a part **before** the question; allow "I can't read this" |
| Bill, receipt, form | ask for a **Pydantic schema**, then do the maths in Python |
| Audio | Whisper (local, free) or an API: `whisper-1`, `gpt-4o-mini-transcribe`, or Gemini with audio parts |
| Video | sample frames (for example 1 every 10 s) and send them to a vision model |

**Voice assistant pipeline:** speech-to-text, then the LLM, then text-to-speech. Spoken replies: short, with no
lists or markdown.
**Live API:** one speech-native model on an open WebSocket; audio streams back in about 1 second.
```
async with client.aio.live.connect(model=LIVE_MODEL, config={"response_modalities": ["AUDIO"],
                                                              "output_audio_transcription": {}}) as session:
    await session.send_client_content(turns={"role": "user", "parts": [{"text": text}]}, turn_complete=True)
    async for msg in session.receive(): ...   # msg.data = audio chunks, transcript in server_content
```

## AI coding assistants (Session 26)
- Give the agent **tests first**, then let it run them and iterate until they're green.
- Use a project memory file (`CLAUDE.md` / `AGENTS.md`): commands, conventions, what not to touch.
- Sandbox it: restrict file paths, set timeouts, review every diff. **You own the code.**
- AI code review is a second pair of eyes, not a replacement: check for injection, secrets and unsafe
  deserialization.
- Beware **slopsquatting**: a hallucinated package name that an attacker has registered. Check every new dependency.
