# 🛠️ Mini Projects: 7 small, complete GenAI apps

The session programs each teach one technique. These mini projects show how the techniques come together into
**small, complete apps** you can run, show to someone, and grow into a portfolio project. Each one is a single
Streamlit web app of about 100-150 lines, with sample data, a provider switch (**Gemini or OpenAI**) in the
sidebar, and a README that explains how it's built and how to make it yours.

| # | App | You'll learn | Builds on | Level |
|---|---|---|---|---|
| 1 | [🎓 Study Buddy Chatbot](01_study_buddy_chatbot/) | System prompts as personas, chat memory, streaming, token cost | Sessions 1, 9, 11, 12 | 🟢 |
| 2 | [📚 Company Policy Q&A](02_policy_qa_rag/) | A complete RAG app: chunking, embeddings, retrieval, citations, "not found" | 13, 14, 15 | 🟡 |
| 3 | [🧾 Resume ↔ Job Matcher](03_resume_job_matcher/) | Structured output, scoring rubrics, prompt chaining, fairness | 9, 10, 27, 28 | 🟢 |
| 4 | [🧾 Expense Assistant](04_expense_assistant/) | Vision, receipt → data, human review, a spending dashboard | 10, 11, 25, 28 | 🟡 |
| 5 | [🧳 Travel Planner Agent](05_travel_planner_agent/) | Tools, the agent loop, guardrails, showing the agent's work | 17, 18 | 🔴 |
| 6 | [📝 Transcript Summarizer](06_transcript_summarizer/) | Long context vs RAG, nested structured output, grounded Q&A | 9, 10, 12, 14 | 🟡 |
| 7 | [🗄️ Chat with Your Data](07_chat_with_data_sql/) | Text-to-SQL, safety guardrails in code, self-correction | 9, 10, 17, 18, 28 | 🔴 |

## Run any of them
```bash
cd 3_Python_Programs/mini_projects/02_policy_qa_rag      # pick a folder
streamlit run app.py
```
They use the same setup as the rest of the course: activate `.venv`, keep your keys in `3_Python_Programs/.env`
(see [GETTING_STARTED.md](../GETTING_STARTED.md)), and install the full requirements (`setup.ps1 -Full` or
`setup.sh --full`). Projects 4 and 7 need their sample data first: run the `make_*.py` script in the folder once.

## How they're built
All seven use one small shared helper, [`llm.py`](llm.py): the same five functions for both providers.

| Function | What it does | Used by |
|---|---|---|
| `stream_chat(provider, system, history)` | a chat reply, streamed piece by piece | 1 |
| `ask(provider, prompt, system)` | one prompt, one text answer | 2, 3, 6, 7 |
| `ask_json(provider, prompt, Schema, image_bytes=...)` | a validated Pydantic object, optionally from an image | 3, 4, 6, 7 |
| `run_agent(provider, system, question, tools, impl)` | the tool-use loop; returns the answer and every tool call | 5 |
| `friendly_error(e)` | a plain-English explanation of an API problem, for the web page | all |

Read `llm.py` once and you'll see that **most GenAI apps are a UI plus these few patterns**.

## Ideas to take them further
- Deploy one (Session 29): Streamlit Community Cloud or a Docker container; keys as secrets, never in the code.
- Add tracing (Session 29, `common/tracing.py`) and an evaluation set (Session 27).
- Combine them: the Expense Assistant saves to SQLite, and Chat with Your Data answers questions about your spending.
- Turn one into your capstone (Session 30).
