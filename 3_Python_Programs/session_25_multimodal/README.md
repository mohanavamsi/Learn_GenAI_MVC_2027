# Session 25 – Multimodal AI (Programs)

> **Level:** 🟡 Intermediate · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** ~5

First run `python 00_make_samples.py`. It creates `data/bill.png` and `data/chart.png`.

| # | Program | What you'll learn |
|---|---|---|
| 1 | `01_vision_*.py` | Images before text; "say if unreadable"; a bill becomes a Pydantic object and we compute the split |
| 2 | `02_whisper_subtitles.py` | Local speech-to-text producing SRT subtitles (needs ffmpeg) |
| 3 | `03_transcribe_api_*.py` | Speech-to-text through the APIs |
| 4 | `04_voice_assistant_*.py` | STT, then the LLM, then TTS; voice-friendly system prompt (needs a microphone and ffmpeg) |
| 5 | `05_video_frames.py` | Video becomes frames for a vision model |
| 6 | `06_live_api_gemini.py` | 🆕 The Live API: one speech-native model on an open connection - first audio in about 1 s, replies saved as WAV |

Audio and video programs need extra packages from `requirements-gpu.txt`. A CPU works for them.

Programs 2, 3 and 5 work on **your own file**: record a short voice note on your phone (or use any MP4) and pass
its path, for example `python 03_transcribe_api_gemini.py my_voice_note.mp3`. Programs 2 and 4 also need
[ffmpeg](https://ffmpeg.org) (Whisper uses it to read audio) (Windows: `winget install ffmpeg`).
