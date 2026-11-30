"""
Session 25 - Part 4 - Voice assistant: microphone -> Whisper (local) -> Gemini -> speaker (pyttsx3).

Three models in a pipeline: speech-to-text, the LLM, text-to-speech.
Spoken replies must avoid lists/markdown/emojis - they sound terrible read aloud.

Needs: pip install openai-whisper sounddevice scipy pyttsx3   (and a microphone)
Run:   python 04_voice_assistant_gemini.py      (speak for 5 seconds after "Listening..."; say "goodbye" to stop)
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import pyttsx3, sounddevice as sd, scipy.io.wavfile as wav, whisper
from common.config import gemini_client, gemini_config, GEMINI_MODEL

SYSTEM = "You are a voice assistant. Reply in 1-3 short spoken sentences. No lists, no markdown, no emojis."
stt, tts = whisper.load_model("base"), pyttsx3.init()
chat = gemini_client().chats.create(model=GEMINI_MODEL, config=gemini_config(system_instruction=SYSTEM, max_output_tokens=150))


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
    reply = chat.send_message(text).text or "Sorry, I have no answer."   # 2. think (chat keeps the history)
    print("Bot:", reply)
    tts.say(reply); tts.runAndWait()                            # 3. text -> speech
