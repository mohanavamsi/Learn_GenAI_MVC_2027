"""
Session 30 - STEP 0: copy the 30 course notes into this folder (data/notes/).

Why? StudyBuddy searches the course notes. Keeping a copy inside the session folder means
the capstone works even if a viewer downloads ONLY the 3_Python_Programs/ folder.

Run once (and again whenever the notes change):
    python 00_copy_course_notes.py
"""
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "4_Course_Notes_Markdown"     # <repository>/4_Course_Notes_Markdown/session_XX.md
TARGET = HERE / "data" / "notes"

if not SOURCE.is_dir():
    raise SystemExit(f"Course notes not found at {SOURCE}. If data/notes/ already has the files, you can skip this step.")

TARGET.mkdir(parents=True, exist_ok=True)
copied = 0
for note in sorted(SOURCE.glob("session_*.md")):
    shutil.copy2(note, TARGET / note.name)
    copied += 1

print(f"Copied {copied} note files into {TARGET}")
print("Next step: python index_notes.py")
