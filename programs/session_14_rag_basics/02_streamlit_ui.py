"""
Session 14 - Bonus - A web chat UI for the RAG app, with a provider switch (OpenAI / Gemini).

Run: streamlit run 02_streamlit_ui.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import streamlit as st
from rag_index import retrieve, format_context, SYSTEM

st.title("📚 Chat with your documents")
provider = st.sidebar.radio("Provider", ["Gemini", "OpenAI"])


def ask(prompt):
    if provider == "OpenAI":
        from common.config import openai_client, OPENAI_MODEL
        return openai_client().responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=prompt,
                                                temperature=0).output_text
    from common.config import gemini_client, gemini_config, GEMINI_MODEL
    return gemini_client().models.generate_content(model=GEMINI_MODEL, contents=prompt,
                                                   config=gemini_config(system_instruction=SYSTEM, temperature=0)).text


if q := st.chat_input("Ask a question about the PDFs"):
    st.chat_message("user").write(q)
    hits = retrieve(q)
    reply = ask(f"<documents>\n{format_context(hits)}\n</documents>\n\nQuestion: {q}")
    with st.chat_message("assistant"):
        st.write(reply)
        with st.expander("Retrieved chunks"):
            for t, m, d in hits:
                st.caption(f'{m["source"]} p.{m["page"]} (distance {d:.3f})')
                st.text(t[:400])
