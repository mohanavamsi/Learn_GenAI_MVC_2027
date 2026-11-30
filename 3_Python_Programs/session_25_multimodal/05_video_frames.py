"""
Session 25 - Part 5 - Sample frames from a video (1 every 10 s) to analyse with a vision model.
Run: python 05_video_frames.py lecture.mp4      -> outputs/frame_000.jpg ...
"""
import pathlib, sys
import cv2

OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)
video = sys.argv[1] if len(sys.argv) > 1 else "lecture.mp4"
if not pathlib.Path(video).exists():
    sys.exit(f"Video not found: {video}\nUsage: python 05_video_frames.py path/to/video.mp4")
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
i = saved = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % int(fps * 10) == 0:
        cv2.imwrite(str(OUT / f"frame_{saved:03d}.jpg"), frame); saved += 1
    i += 1
print(f"Saved {saved} frames. Send them (with timestamps) to 01_vision_*.py style code to summarise the video.")
