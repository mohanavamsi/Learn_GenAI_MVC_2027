"""
Session 25 - Part 4 - Speech-to-text with Whisper (open source, local) + SRT subtitles.
Great for subtitling your MVC videos!

Needs: pip install openai-whisper   and ffmpeg installed (https://ffmpeg.org)
Run:   python 02_whisper_subtitles.py path/to/audio_or_video.mp4
"""
import pathlib
import shutil
import sys

import whisper


def ts(t):
    """Seconds -> SRT timestamp, e.g. 75.5 -> 00:01:15,500"""
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02}:{m:02}:{s:06.3f}".replace(".", ",")


path = sys.argv[1] if len(sys.argv) > 1 else "lecture_clip.mp3"
if not pathlib.Path(path).exists():
    sys.exit(f"File not found: {path}\nUsage: python 02_whisper_subtitles.py path/to/audio_or_video.mp4")
if not shutil.which("ffmpeg"):                 # Whisper uses ffmpeg to read audio/video files
    sys.exit("ffmpeg is not installed. Install it from https://ffmpeg.org (Windows: winget install ffmpeg), "
             "then open a new terminal.")

model = whisper.load_model("small")            # tiny / base / small / medium / large / turbo
result = model.transcribe(path)                # auto-detects the language
print("Language:", result["language"])
with open(path.rsplit(".", 1)[0] + ".srt", "w", encoding="utf-8") as f:
    for i, seg in enumerate(result["segments"], 1):
        f.write(f"{i}\n{ts(seg['start'])} --> {ts(seg['end'])}\n{seg['text'].strip()}\n\n")
print("Wrote subtitles:", path.rsplit(".", 1)[0] + ".srt")
