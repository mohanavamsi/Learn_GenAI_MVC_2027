"""
Session 30 - StudyBuddy web app (Streamlit, Session 29).

Run:  streamlit run ui.py
Pick the AI provider in the sidebar. Errors are shown as a friendly message, not a crash.
"""
import importlib

import streamlit as st

st.set_page_config(page_title="StudyBuddy AI", page_icon="🎓")
st.title("🎓 StudyBuddy AI")
st.caption("Your assistant for *Learning Generative AI in 30 Sessions* - MVC")

# ---- sidebar: provider + reset
with st.sidebar:
    provider = st.radio("AI provider", ["gemini", "openai"])
    if st.button("Start a new chat"):
        st.session_state.history = []
    st.markdown("**Try:**\n- Explain attention like I'm 12\n- Quiz me on session 13\n- 1, 3, 2, 4, 1")


@st.cache_resource            # import each provider module only once
def load_chat(name):
    return importlib.import_module(f"studybuddy_{name}").chat


# ---- show the conversation so far
st.session_state.setdefault("history", [])
for message in st.session_state.history:
    st.chat_message(message["role"]).markdown(message["content"])

# ---- handle a new question
if question := st.chat_input("Ask about any session, or say 'quiz me on session 6'"):
    st.session_state.history.append({"role": "user", "content": question})
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = load_chat(provider)(st.session_state.history)
            st.markdown(answer)
            st.session_state.history.append({"role": "assistant", "content": answer})
        except SystemExit as e:                 # missing API key (from common/config.py)
            st.error(f"Setup needed: {e}")
        except Exception as e:
            st.error(f"Something went wrong: {e}")
