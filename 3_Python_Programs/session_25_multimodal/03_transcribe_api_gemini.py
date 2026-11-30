"""
Session 25 - Bonus - Speech-to-text via Gemini (audio is just another input part).

The audio file is sent as bytes next to the text instruction, exactly like the images in 01_vision_*.py.
Use any short recording: a voice note from your phone (mp3, m4a, wav, ogg) works well.

Run:      python 03_transcribe_api_gemini.py path/to/audio.mp3
Expected: the transcript, then a 2-line summary.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import mimetypes
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL

# STEP 1: which file? (given on the command line)
path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "audio.mp3")
if not path.exists():
    sys.exit(f"Audio file not found: {path}\nUsage: python 03_transcribe_api_gemini.py path/to/your_recording.mp3")
mime = mimetypes.guess_type(path.name)[0] or "audio/mpeg"          # e.g. audio/mpeg, audio/wav

# STEP 2: send the audio bytes + the instruction in one request
audio = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)
r = gemini_client().models.generate_content(model=GEMINI_MODEL, config=gemini_config(),
                                            contents=[audio, "Transcribe this audio. Then give a 2-line summary."])
print(r.text)
