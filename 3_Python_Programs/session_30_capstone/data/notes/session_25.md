title: Multimodal AI - Vision, Audio & Video
module: Module 5 - Beyond Text

# Session Overview

Humans understand the world through sight, sound and language together. **Multimodal AI** does the same: models that read images and documents, transcribe and generate speech, and understand or create video. Today we learn how multimodal models are built and use them to analyze images, extract data from documents, transcribe audio, and build a voice assistant pipeline.

## Learning Objectives

- Understand how vision-language models connect image encoders to LLMs
- Use a vision model for image description, chart reading, OCR-style extraction and comparisons
- Understand speech-to-text (Whisper) and text-to-speech
- Build a voice assistant pipeline: listen, think, speak
- Understand native audio / real-time voice models at a high level
- Understand video understanding and video generation basics
- Know multimodal limitations and prompting tips

## Prerequisites

- Sessions 6, 11, 24
- `pip install openai google-genai python-dotenv`, `pip install openai-whisper pyttsx3 pypdf` (and ffmpeg installed for Whisper)

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | AI reads a handwritten note and a chart |
| 05:00 - 15:00 | How multimodal models work | Encoders, projection, unified tokens |
| 15:00 - 30:00 | Vision hands-on | Describe, extract, compare, read charts and PDFs |
| 30:00 - 47:00 | Audio | Whisper STT, TTS, voice assistant pipeline, real-time Live API |
| 47:00 - 52:00 | Video | Understanding and generation |
| 52:00 - 55:00 | Limitations & tips | Common failure modes |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 26 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! I took a photo of my handwritten to-do list, a screenshot of a messy sales chart, and a scanned restaurant bill. I gave all three to an AI model. In seconds: the to-do list as clean text, three insights from the chart, and the bill as structured JSON with the total split between four friends. That's multimodal AI. Today we learn how it works and build with it.

# Part 2 - How Multimodal Models Work (05:00 - 15:00)

## Vision-language models (VLMs)

```
image --> [VISION ENCODER (e.g. ViT)] --> image patch embeddings --> [PROJECTION] --> "image tokens"
                                                                                         |
text  --> [TOKENIZER + EMBEDDING] ---------------------------------------------> text tokens
                                                                                         |
                                                     [LLM processes all tokens together] --> text answer
```

- A **Vision Transformer (ViT)** splits the image into patches (e.g. 16x16 pixels), embeds each patch, and runs a Transformer over them, the same architecture as Session 6 applied to images.
- A **projection layer** maps image embeddings into the LLM's embedding space.
- The LLM then attends to image tokens and text tokens together.

> The image becomes a "sentence" written in a visual language. The projection layer is a translator that turns visual words into words the LLM can read.

## Approaches to multimodality

| Approach | Description |
|---|---|
| Encoder + LLM (adapter) | Pretrained vision encoder connected to a pretrained LLM (e.g. LLaVA) |
| Natively multimodal | Trained on mixed text, images and audio from early on |
| Any-to-any | Inputs and outputs across modalities (e.g. text and audio in, speech out) |

## What modern multimodal models can do

- Describe photos, diagrams, screenshots, UI mockups
- Read charts and tables, and answer questions about them
- Extract text from images and scanned documents (OCR-like)
- Compare multiple images
- Analyze PDFs with text, tables and figures
- Operate computers from screenshots ("computer use" agents)

# Part 3 - Vision Hands-on (15:00 - 30:00)

```
# 3_Python_Programs/session_25_multimodal/01_vision_openai.py
# Gemini version: 01_vision_gemini.py
import base64
from pydantic import BaseModel
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()


def image_part(name):
    b64 = base64.standard_b64encode(data_path(__file__, name).read_bytes()).decode()
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


# 1. read a chart (images BEFORE the question; allow "unreadable")
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    image_part("chart.png"),
    {"type": "input_text", "text": "List the values you can read, then give 2 insights. "
                                   "If a value is hard to read, say so instead of guessing."}]}])
print("CHART:\n", r.output_text)


# 2. bill -> validated structured data, then compute with normal code
class Item(BaseModel):
    name: str
    qty: int
    price: float


class Bill(BaseModel):
    items: list[Item]
    subtotal: float
    tax: float
    total: float


bill = client.responses.parse(model=OPENAI_MODEL, text_format=Bill, input=[{"role": "user", "content": [
    image_part("bill.png"), {"type": "input_text", "text": "Extract this restaurant bill."}]}]).output_parsed
print("\nBILL:", bill)
print("Per person (4 friends): Rs", round(bill.total / 4, 2))
```

## PDFs with charts and tables

Models read the charts and tables inside a PDF, not just its text. Send the whole file (as in Session 11):

```
# Gemini: a PDF is one more Part next to the question
pdf = types.Part.from_bytes(data=pathlib.Path("annual_report.pdf").read_bytes(), mime_type="application/pdf")
r = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(),
        contents=[pdf, "Summarize the revenue chart on page 3 and the risks section."])

# OpenAI: the PDF goes in an input_file part
b64 = base64.standard_b64encode(pathlib.Path("annual_report.pdf").read_bytes()).decode()
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    {"type": "input_file", "filename": "annual_report.pdf", "file_data": f"data:application/pdf;base64,{b64}"},
    {"type": "input_text", "text": "Summarize the revenue chart on page 3 and the risks section."}]}])
```

## Vision prompting tips

- Put images **before** the question.
- Label multiple images ("Image 1:", "Image 2:").
- Ask the model to describe what it sees before reasoning about it.
- Ask it to say when something is unreadable, to reduce guessed values.
- Use reasonable resolution: tiny text needs a higher-resolution image or a crop. Images cost tokens (roughly proportional to pixel area).

# Part 4 - Audio (30:00 - 47:00)

## Speech-to-text (STT / ASR)

**Whisper** (OpenAI, open source) is an encoder-decoder Transformer trained on hundreds of thousands of hours of multilingual audio. It turns audio into a spectrogram ("an image of sound"), encodes it, and decodes text. It supports transcription and translation to English.

```
# Simplified from 3_Python_Programs/session_25_multimodal/02_whisper_subtitles.py
import whisper
model = whisper.load_model("small")          # tiny, base, small, medium, large / turbo
result = model.transcribe("lecture_clip.mp3")   # auto-detects language
print(result["language"], result["text"][:500])
for seg in result["segments"][:5]:
    print(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")
```

Use case for the channel: automatic subtitles for MVC videos (Whisper output can be saved as SRT).

## Text-to-speech (TTS)

Modern neural TTS produces natural, expressive voices; some services clone voices from short samples, which needs consent.

| Option | Type |
|---|---|
| ElevenLabs, OpenAI TTS, Google Cloud TTS, Azure Speech | Cloud APIs, high quality, many languages |
| Piper, Coqui XTTS, Kokoro, Bark | Open-source local models |
| pyttsx3 | Uses OS voices offline; basic quality, good for demos |

## Voice assistant pipeline

```
[Microphone] -> [STT: Whisper] -> text -> [LLM] -> reply text -> [TTS] -> [Speaker]
```

```
# 3_Python_Programs/session_25_multimodal/04_voice_assistant_openai.py
# Gemini version: 04_voice_assistant_gemini.py
import pyttsx3, sounddevice as sd, scipy.io.wavfile as wav, whisper
from common.config import openai_client, OPENAI_MODEL

stt, tts, llm, history = whisper.load_model("base"), pyttsx3.init(), openai_client(), []
SYSTEM = "You are a voice assistant. Reply in 1-3 short spoken sentences. No lists, no markdown, no emojis."


def record(seconds=5, rate=16000, path="input.wav"):
    print("Listening...")
    audio = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="int16"); sd.wait()
    wav.write(path, rate, audio)
    return path


while True:
    text = stt.transcribe(record())["text"].strip()            # 1. speech -> text
    print("You:", text)
    if not text or "goodbye" in text.lower():
        break
    history.append({"role": "user", "content": text})
    reply = llm.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=history,
                                 max_output_tokens=150).output_text   # 2. think
    history.append({"role": "assistant", "content": reply})
    print("Bot:", reply)
    tts.say(reply); tts.runAndWait()                            # 3. text -> speech
```

(`pip install sounddevice scipy` for recording.)

## Native audio models

Pipelines add latency (STT, LLM, TTS in sequence). **Speech-to-speech** models process audio directly, handle interruptions, and preserve tone and emotion, enabling real-time voice conversations. Several providers offer realtime voice APIs.

## Real-time voice: the Gemini Live API (hands-on)

A **live** session is one open connection (a WebSocket) to a speech-native model. You send your turn, and the
spoken answer streams back while the model is still generating, so the first sound arrives in about a second. The
session remembers the conversation until you close it. Live models answer in **audio**. Ask for a transcript too, so
you can print the words:

```
# 3_Python_Programs/session_25_multimodal/06_live_api_gemini.py  (the key part)
CONFIG = {"response_modalities": ["AUDIO"], "output_audio_transcription": {}}
async with client.aio.live.connect(model=LIVE_MODEL, config=CONFIG) as session:      # ONE open connection
    await session.send_client_content(turns={"role": "user", "parts": [{"text": text}]}, turn_complete=True)
    async for msg in session.receive():
        if msg.data:                                        # raw 16-bit PCM audio at 24 kHz
            audio.extend(msg.data)
        if msg.server_content and msg.server_content.output_transcription:
            print(msg.server_content.output_transcription.text, end="")
        if msg.server_content and msg.server_content.turn_complete:
            break
```

In testing, the first audio arrived after about 1 second, and a follow-up like "give me one example" worked
because the session keeps the context. Each reply is saved as a WAV file. To talk instead of type, stream your
microphone with `session.send_realtime_input(audio=...)`. OpenAI's equivalent is the Realtime API.

For plain transcription, OpenAI's newer `gpt-4o-mini-transcribe` and `gpt-4o-transcribe` models sit next to
`whisper-1` (set `OPENAI_TRANSCRIBE_MODEL` in `.env` for `03_transcribe_api_openai.py`).

!! Note the system prompt for voice: "no lists, no markdown". Text that looks good on screen sounds terrible when read aloud. This connects back to Session 9's "explain why" principle.

# Part 5 - Video (47:00 - 52:00)

## Video understanding

- Sample frames from video (e.g. 1 per second) and send them as images with timestamps, plus the audio transcript.
- Some models accept video input natively and can reason over long videos.
- Use cases: summarizing lectures, finding moments in footage, safety monitoring, sports analysis.

```
# Simplified from 3_Python_Programs/session_25_multimodal/05_video_frames.py (sample frames for a vision model)
import cv2
cap = cv2.VideoCapture("lecture.mp4"); fps = cap.get(cv2.CAP_PROP_FPS); i = 0; saved = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    if i % int(fps * 10) == 0:                     # one frame every 10 seconds
        cv2.imwrite(f"frame_{saved:03d}.jpg", frame); saved += 1
    i += 1
```

## Video generation

Diffusion transformers extended to space **and time** generate short clips from text or images (Sora, Veo, Runway, Kling, open models). Challenges: temporal consistency, physics, long durations, compute cost, and the same deepfake concerns as images.

# Part 6 - Limitations & Tips (52:00 - 55:00)

| Limitation | Tip |
|---|---|
| Small text and dense tables misread | Higher resolution, crop regions, ask for uncertainty flags |
| Counting and precise spatial reasoning | Verify counts; ask for step-by-step enumeration |
| Hallucinated details | Ask "only describe what is clearly visible" |
| Chart value estimation | Ask for approximate values; get the underlying data when possible |
| Accents, noise in audio | Better microphones; larger Whisper models; domain vocabulary prompts |
| Privacy (faces, voices) | Get consent; avoid identifying people; follow local laws |

# Part 7 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- VLMs encode images into tokens an LLM can attend to alongside text.
- Vision models read photos, charts, screenshots, documents, and extract structured data.
- Voice assistants chain STT, LLM and TTS; native speech models reduce latency.
- Video understanding = frames + transcript (or native video input).
- Prompt for honesty about unreadable or uncertain details.

## Quiz

1. How does a Vision Transformer process an image?
2. What does the projection layer do in a VLM?
3. What are the three stages of a classic voice assistant pipeline?
4. Why should a voice assistant avoid markdown and lists?
5. How can you analyze a video with an image-only model?

### Answers

1. It splits the image into patches, embeds each patch, and processes them with a Transformer.
2. Maps image embeddings into the LLM's token embedding space.
3. Speech-to-text, LLM reasoning, text-to-speech.
4. They don't translate well into speech; the TTS would read symbols or produce awkward speech.
5. Sample frames at intervals, send them as images with timestamps, plus a transcript of the audio.

## Homework

1. Extract structured JSON from 5 receipts or bills; compute totals with code.
2. Generate subtitles for one of your videos with Whisper.
3. Build the voice assistant and give it a persona; record a short demo.

## Next session

> Session 26: Code generation and AI coding assistants. How models write code, how tools like Claude Code and Copilot work, and how to use them productively and safely. See you on MVC!
