# 📝 Mini Project 6: Meeting & YouTube Transcript Summarizer

> **Level:** 🟡 Intermediate · **Builds on:** Sessions 9, 10, 12, 14 · **API key:** Gemini or OpenAI · **1 request per summary, 1 per question**

Paste or upload a transcript (or give a YouTube link) and get a structured summary: TL;DR, key points, decisions,
action items with owners and deadlines, open questions, and chapters with timestamps. Then ask questions about it.

## Run it
```bash
cd 3_Python_Programs/mini_projects/06_transcript_summarizer
streamlit run app.py
pip install youtube-transcript-api     # optional, only for YouTube links
```
Click **📄 Load the sample meeting**, then **✨ Summarize**. Subtitle files (`.srt`, `.vtt`) are converted to
`[mm:ss] text` lines automatically. Session 25's `02_whisper_subtitles.py` makes `.srt` files from any recording.

## How it works
```
transcript (paste / file / YouTube captions) -> ONE call with the whole text -> Summary (Pydantic) -> tables and lists
                                             \-> questions: whole transcript + question -> answer with [mm:ss] evidence
```
| Piece | Where in `app.py` | Session |
|---|---|---|
| Long context instead of RAG | the whole transcript in one prompt (`MAX_CHARS`) | 12 |
| Nested structured output | `Summary` with lists of `ActionItem` and `Chapter` | 10 |
| Subtitle parsing | `clean_subtitles()` | 25 |
| Grounded answers with evidence | the Q&A system prompt | 9, 14 |

**Why no RAG here?** A one-hour meeting is about 10,000 tokens, which fits easily in today's context windows.
RAG (Mini Project 2) is for collections far too big to send at once. Choosing between them is a real design decision.

## Try this
- Ask "Do we support Hindi at launch?" (answered, with a timestamp) and "What's the budget?" (not discussed).
- Summarize the captions of one of your favourite YouTube lectures.
- Check whether every action item has the right owner, then compare providers.

## Make it yours
- Record a meeting, transcribe it with Whisper (Session 25), and summarize it end to end.
- Email or Slack the action items automatically.
- For very long videos, summarize in chunks, then summarize the summaries ("map-reduce").
