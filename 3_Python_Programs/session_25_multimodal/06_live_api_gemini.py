"""
Session 25 - New in 2027 - Real-time conversation with the Gemini Live API.

The voice assistant in 04_voice_assistant_*.py chains three separate models (speech-to-text -> LLM ->
text-to-speech), so every reply waits for all three. A LIVE model is one speech-native model on an open
connection (a WebSocket): it streams its spoken answer back while it is still generating, and remembers
the conversation for as long as the connection stays open.

Live models answer in AUDIO. We also ask for a transcript of that audio, print it as it arrives, and
save each spoken reply as a WAV file you can play. (Sending your microphone instead of typed text is
the next step: session.send_realtime_input(audio=...).)

Run:      python 06_live_api_gemini.py      (type a message; Enter on an empty line to quit)
Expected: the transcript of each spoken reply, and outputs/live_reply_1.wav, live_reply_2.wav ...
Model:    set GEMINI_LIVE_MODEL in .env (live models have "live" or "native-audio" in their name).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import asyncio, os, time, wave
from common.config import gemini_client

LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)
CONFIG = {
    "response_modalities": ["AUDIO"],                 # live models speak their answers
    "output_audio_transcription": {},                 # ...and we also want the words as text
    "system_instruction": "You are a friendly GenAI tutor. Answer in one or two short spoken sentences.",
}


def save_wav(path, pcm_bytes):
    """Live audio arrives as raw 16-bit PCM at 24,000 samples per second; a WAV header makes it playable."""
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(24000)
        f.writeframes(pcm_bytes)


async def main():
    client = gemini_client()
    # STEP 1: open ONE connection and keep it open for the whole conversation
    async with client.aio.live.connect(model=LIVE_MODEL, config=CONFIG) as session:
        print(f"Connected to {LIVE_MODEL}. Type a message (Enter on an empty line to quit).")
        turn = 0
        while text := input("\nYou: ").strip():
            turn += 1
            t0, first, audio = time.time(), None, bytearray()
            # STEP 2: send the user's turn
            await session.send_client_content(turns={"role": "user", "parts": [{"text": text}]}, turn_complete=True)
            print("Gemini (speaking): ", end="", flush=True)
            # STEP 3: receive the answer as it streams in - audio chunks plus transcript pieces
            async for msg in session.receive():
                if msg.data:                                          # a chunk of spoken audio
                    first = first or time.time()
                    audio.extend(msg.data)
                content = msg.server_content
                if content and content.output_transcription and content.output_transcription.text:
                    print(content.output_transcription.text, end="", flush=True)
                if content and content.turn_complete:                 # the model finished this answer
                    break
            # STEP 4: save the spoken reply so you can listen to it
            path = OUT / f"live_reply_{turn}.wav"
            save_wav(path, bytes(audio))
            print(f"\n   [first audio after {first - t0 if first else 0:.1f}s, "
                  f"{len(audio) / 48000:.1f}s of speech saved to {path.name}]")

asyncio.run(main())
