"""
Session 30 - StudyBuddy web app (Streamlit, Session 29).

Run:  streamlit run ui.py
Pick the AI provider in the sidebar. Errors are shown as a friendly message, not a crash.

Each browser tab is its own conversation: its chat history AND its quiz answer key live in
st.session_state, so two people using the app at the same time never see each other's quiz.
"""
import importlib
import threading
import time

import streamlit as st
from studybuddy_common import get_quiz_state, reset_quiz, set_quiz_state

st.set_page_config(page_title="StudyBuddy AI", page_icon="🎓")
st.title("🎓 StudyBuddy AI")
st.caption("Your assistant for *Learning Generative AI in 30 Sessions* - MVC")

# ---- this conversation's memory: chat history + its own quiz answer key
st.session_state.setdefault("history", [])
st.session_state.setdefault("quiz", {})

# ---- sidebar: provider + reset
with st.sidebar:
    provider = st.radio("AI provider", ["gemini", "openai"])
    if st.button("Start a new chat"):
        st.session_state.history = []
        st.session_state.quiz = {}                 # forget the old quiz too
        reset_quiz()
    st.markdown("**Try:**\n- Explain attention like I'm 12\n- Quiz me on session 13\n- 1, 3, 2, 4, 1")


@st.cache_resource            # import each provider module only once
def load_chat(name):
    return importlib.import_module(f"studybuddy_{name}").chat


@st.cache_resource            # one lock shared by all users: answer one question at a time
def quiz_lock():
    return threading.Lock()


def word_by_word(text):
    """Show the finished answer as a stream, like the Session 29 chat UI."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.01)


# ---- show the conversation so far
for message in st.session_state.history:
    st.chat_message(message["role"]).markdown(message["content"])

# ---- handle a new question
if question := st.chat_input("Ask about any session, or say 'quiz me on session 6'"):
    st.session_state.history.append({"role": "user", "content": question})
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."), quiz_lock():
                set_quiz_state(st.session_state.quiz)              # load THIS user's quiz
                answer = load_chat(provider)(st.session_state.history)
                st.session_state.quiz = get_quiz_state()           # save it back for this user
            st.write_stream(word_by_word(answer))
            st.session_state.history.append({"role": "assistant", "content": answer})
        except SystemExit as e:                 # missing API key (from common/config.py)
            st.error(f"Setup needed: {e}")
        except Exception as e:
            st.error(f"Something went wrong: {e}")
