"""
Mini Project 6 - Meeting & YouTube Transcript Summarizer (intermediate)

Paste or upload a transcript (or give a YouTube link) and get a structured summary: TL;DR, key points,
decisions, action items with owners, chapters with timestamps - then ask questions about it.
What it shows:
  * LONG CONTEXT instead of RAG: a transcript fits in the context window, so we send all of it    - Session 12
  * STRUCTURED OUTPUT turns a messy conversation into tables you can act on                      - Session 10
  * GROUNDED Q&A: answers quote the transcript with timestamps, or say "not discussed"          - Sessions 9, 14
YouTube links need the optional package:  pip install youtube-transcript-api

Run (from this folder):   streamlit run app.py
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
import re
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field
from llm import PROVIDERS, ask, ask_json, friendly_error, model_name

HERE = pathlib.Path(__file__).parent
MAX_CHARS = 200_000          # about 50,000 tokens - well inside today's context windows; trims very long videos


# ---------- STEP 1: the shape of a good summary ----------
class ActionItem(BaseModel):
    owner: str
    task: str
    due: str = Field(description="Deadline if mentioned, otherwise 'not set'")


class Chapter(BaseModel):
    time: str = Field(description="Start time like 03:15, taken from the transcript")
    title: str


class Summary(BaseModel):
    title: str
    tldr: str = Field(description="Two sentences a busy person can read")
    key_points: list[str]
    decisions: list[str]
    action_items: list[ActionItem]
    open_questions: list[str]
    chapters: list[Chapter]


# ---------- STEP 2: get the transcript (paste, upload or YouTube) ----------
def clean_subtitles(text):
    """Turn .srt/.vtt subtitles into '[mm:ss] text' lines; plain text passes through unchanged."""
    if "-->" not in text:
        return text
    lines, stamp = [], None
    for line in text.splitlines():
        if m := re.match(r"(\d\d):(\d\d):(\d\d)[,.]\d+ -->", line):
            stamp = f"{int(m[1]) * 60 + int(m[2]):02d}:{m[3]}"
        elif line.strip() and not line.strip().isdigit() and not line.startswith("WEBVTT") and stamp:
            lines.append(f"[{stamp}] {line.strip()}")
    return "\n".join(lines)


def youtube_transcript(url):
    from youtube_transcript_api import YouTubeTranscriptApi
    video_id = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    if not video_id:
        raise ValueError("That doesn't look like a YouTube video link.")
    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):                                   # newer versions of the package
        parts = [(s.start, s.text) for s in api.fetch(video_id[1])]
    else:                                                       # older versions
        parts = [(p["start"], p["text"]) for p in YouTubeTranscriptApi.get_transcript(video_id[1])]
    return "\n".join(f"[{int(t) // 60:02d}:{int(t) % 60:02d}] {text}" for t, text in parts)


st.set_page_config(page_title="Transcript Summarizer", page_icon="📝", layout="wide")
st.title("📝 Meeting & YouTube Transcript Summarizer")

with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    st.caption(f"Model: `{model_name(provider)}`")
    if st.button("📄 Load the sample meeting"):
        st.session_state.transcript = (HERE / "samples" / "team_meeting.txt").read_text(encoding="utf-8")

source = st.radio("Transcript source", ["Paste / sample", "Upload .txt / .srt / .vtt", "YouTube link"], horizontal=True)
if source == "Upload .txt / .srt / .vtt":
    if up := st.file_uploader("Transcript file", type=["txt", "srt", "vtt"]):
        st.session_state.transcript = clean_subtitles(up.getvalue().decode("utf-8", errors="ignore"))
elif source == "YouTube link":
    url = st.text_input("YouTube URL (the video must have captions)")
    if url and st.button("Get transcript"):
        try:
            st.session_state.transcript = youtube_transcript(url)
        except ImportError:
            st.warning("Install the optional package first:  pip install youtube-transcript-api")
        except Exception as e:
            st.error(f"Couldn't get captions: {e}")
transcript = st.text_area("Transcript", key="transcript", height=220, placeholder="[00:00] Speaker: ...")
if len(transcript) > MAX_CHARS:
    st.warning(f"Very long transcript: only the first {MAX_CHARS:,} characters are used.")
    transcript = transcript[:MAX_CHARS]

# ---------- STEP 3: one structured call over the WHOLE transcript ----------
if st.button("✨ Summarize", type="primary", disabled=not transcript.strip()):
    try:
        with st.spinner("Reading the whole transcript..."):
            st.session_state.summary = ask_json(
                provider, f"<transcript>\n{transcript}\n</transcript>\nSummarize this transcript. Use only what was "
                          "said; take chapter times from the [mm:ss] stamps.", Summary)
            st.session_state.qa = []
    except (Exception, SystemExit) as e:
        st.error(friendly_error(e))

if s := st.session_state.get("summary"):
    st.header(s.title)
    st.info(s.tldr)
    a, b = st.columns(2)
    a.subheader("🔑 Key points"); a.write("\n".join(f"- {p}" for p in s.key_points))
    b.subheader("✅ Decisions"); b.write("\n".join(f"- {d}" for d in s.decisions) or "-")
    st.subheader("📌 Action items")
    st.dataframe(pd.DataFrame([i.model_dump() for i in s.action_items]), hide_index=True)
    a, b = st.columns(2)
    a.subheader("❓ Open questions"); a.write("\n".join(f"- {q}" for q in s.open_questions) or "-")
    b.subheader("⏱️ Chapters"); b.write("\n".join(f"- `{c.time}` {c.title}" for c in s.chapters))
    st.download_button("⬇️ Download as Markdown", file_name="summary.md", data=(
        f"# {s.title}\n\n{s.tldr}\n\n## Decisions\n" + "\n".join(f"- {d}" for d in s.decisions)
        + "\n\n## Action items\n" + "\n".join(f"- {i.owner}: {i.task} (due: {i.due})" for i in s.action_items)))

    # ---------- STEP 4: ask questions - grounded in the transcript, with timestamps ----------
    st.subheader("💬 Ask about this transcript")
    for q, a_ in st.session_state.get("qa", []):
        st.chat_message("user").write(q); st.chat_message("assistant").write(a_)
    if q := st.chat_input("e.g. Who records the video, and when?"):
        try:
            answer = ask(provider, f"<transcript>\n{transcript}\n</transcript>\nQuestion: {q}",
                         system="Answer only from the transcript and quote the [mm:ss] time of your evidence. "
                                "If it wasn't discussed, say so.")
            st.session_state.qa.append((q, answer))
            st.rerun()
        except (Exception, SystemExit) as e:
            st.error(friendly_error(e))
