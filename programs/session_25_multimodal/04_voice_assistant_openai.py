"""
Session 25 - Part 4 - Voice assistant: microphone -> Whisper (local) -> OpenAI -> speaker (pyttsx3).
Spoken replies must avoid lists/markdown/emojis - they sound terrible read aloud.

Needs: pip install openai-whisper sounddevice scipy pyttsx3
Run:   python 04_voice_assistant_openai.py      (say "goodbye" to stop)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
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
