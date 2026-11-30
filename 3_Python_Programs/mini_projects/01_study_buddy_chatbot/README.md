# 🎓 Mini Project 1: Study Buddy Chatbot

> **Level:** 🟢 Beginner · **Builds on:** Sessions 1, 9, 11, 12 · **API key:** Gemini or OpenAI · **1 request per message**

A chat app with a personality, memory and streaming replies: the "hello world" of GenAI products.

## Run it
```bash
cd 3_Python_Programs/mini_projects/01_study_buddy_chatbot
streamlit run app.py
```
Your browser opens the app. Pick a provider and a persona in the sidebar and start chatting.

## How it works
```
you type -> [ system prompt (persona) + last N messages ] -> LLM -> reply streams in -> saved to the history
```
| Piece | Where in `app.py` | Session |
|---|---|---|
| Persona = system prompt | `PERSONAS` + the sidebar selectbox | 9 |
| Memory = resending the history | `st.session_state.messages[-memory:]` | 1, 12 |
| Streaming | `st.write_stream(stream_chat(...))` | 11, 29 |
| Cost awareness | the token estimate in the sidebar | 12 |
| Both providers | `../llm.py` | 1 |

## Try this
- Tell it your name, set **Memory** to 2, chat a little, then ask "What's my name?" It has forgotten, because it only saw the last 2 messages.
- Use the same question with two personas. Only the system prompt changed.
- Set temperature to 0 and ask the same question twice, then do the same at 1.0.

## Make it yours
- Add your own persona (a language teacher? a Python debugger?) to `PERSONAS`.
- Summarise old messages instead of dropping them (see `session_12_tokens_context_cost/03_memory_compaction_*.py`).
- Save chats to a file and load them back.
