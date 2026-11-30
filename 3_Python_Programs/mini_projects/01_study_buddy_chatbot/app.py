"""
Mini Project 1 - Study Buddy Chatbot (beginner)

A chat app with a personality, memory and streaming replies - the "hello world" of GenAI products.
What it shows:
  * a SYSTEM PROMPT turns the same model into different assistants (pick a persona in the sidebar)  - Session 9
  * the model has no memory: the app resends the history, trimmed to the last N messages           - Sessions 1, 12
  * STREAMING: words appear as they are generated                                                     - Session 11
  * a live token estimate, so you can see the conversation getting more expensive                    - Session 12

Run (from this folder):   streamlit run app.py
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
import json
import streamlit as st
from llm import PROVIDERS, friendly_error, model_name, stream_chat

PERSONAS = {
    "Patient tutor": "You are a patient tutor for beginners learning Generative AI. Explain simply, use one everyday "
                     "analogy, and end with a short question that checks understanding.",
    "Interview coach": "You are an interview coach for AI/ML jobs. Ask one interview question at a time, wait for the "
                       "answer, then give honest feedback: what was good, what was missing, a model answer.",
    "Explain like I'm 10": "Explain everything as if to a curious 10-year-old: short sentences, fun examples, no jargon.",
    "Quiz master": "You run quick quizzes. Ask one multiple-choice question (A-D) at a time on the topic the learner "
                   "gives, then say if they were right and why.",
}

st.set_page_config(page_title="Study Buddy", page_icon="🎓")
st.title("🎓 Study Buddy")

# ---- STEP 1: settings in the sidebar
with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    persona = st.selectbox("Persona (the system prompt)", list(PERSONAS))
    memory = st.slider("Memory: messages sent each turn", 2, 30, 12,
                       help="The model remembers nothing. The app resends only the latest N messages.")
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.7)
    st.caption(f"Model: `{model_name(provider)}` (change it in .env)")
    with st.expander("See the system prompt"):
        st.write(PERSONAS[persona])
    if st.button("🧹 New chat"):
        st.session_state.messages = []

st.session_state.setdefault("messages", [])

# ---- STEP 2: show the conversation so far
for m in st.session_state.messages:
    st.chat_message(m["role"]).markdown(m["content"])

# ---- STEP 3: a new message -> send the trimmed history -> stream the reply
if question := st.chat_input("Ask me anything about AI..."):
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").markdown(question)
    sent = st.session_state.messages[-memory:]                      # memory = only the last N messages
    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_chat(provider, PERSONAS[persona], sent, temperature))
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except (Exception, SystemExit) as e:
            st.error(friendly_error(e))

# ---- STEP 4: what did that cost? (rule of thumb: 1 token ~ 4 characters)
if st.session_state.messages:
    sent_chars = sum(len(m["content"]) for m in st.session_state.messages[-memory:]) + len(PERSONAS[persona])
    st.sidebar.metric("Tokens sent next turn (estimate)", f"~{sent_chars // 4:,}")
    st.sidebar.download_button("⬇️ Download chat", json.dumps(st.session_state.messages, indent=2, ensure_ascii=False),
                               file_name="study_buddy_chat.json")
