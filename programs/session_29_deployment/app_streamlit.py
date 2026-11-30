"""
Session 29 - Part 3 - Streaming chat UI with Streamlit and a provider switch (OpenAI / Gemini).

Run: streamlit run app_streamlit.py
Deploy: Streamlit Community Cloud or Hugging Face Spaces (set the API keys as secrets there).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import streamlit as st
from common.config import OPENAI_MODEL, GEMINI_MODEL

SYSTEM = "You are a friendly GenAI tutor. Explain simply, with an analogy when useful."
st.set_page_config(page_title="MVC GenAI Tutor", page_icon="🎓")
st.title("🎓 MVC GenAI Tutor")
st.caption("Ask anything about the Learning Generative AI in 30 Sessions course")

with st.sidebar:
    provider = st.radio("Provider", ["Gemini", "OpenAI"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    st.chat_message(m["role"]).markdown(m["content"])


def stream_reply(history):
    """Yield text pieces as they arrive (st.write_stream displays them live)."""
    if provider == "OpenAI":
        from common.config import openai_client
        with openai_client().responses.stream(model=OPENAI_MODEL, instructions=SYSTEM, input=history,
                                              temperature=temperature) as s:
            for event in s:
                if event.type == "response.output_text.delta":
                    yield event.delta
    else:
        from google.genai import types
        from common.config import gemini_client, gemini_config
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in history]
        for chunk in gemini_client().models.generate_content_stream(
                model=GEMINI_MODEL, contents=contents,
                config=gemini_config(system_instruction=SYSTEM, temperature=temperature)):
            yield chunk.text or ""


if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)
    with st.chat_message("assistant"):
        reply = st.write_stream(stream_reply(st.session_state.messages[-20:]))   # cap history length
    st.session_state.messages.append({"role": "assistant", "content": reply})
