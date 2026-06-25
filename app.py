"""A simple web chat UI for the RAG study buddy.

Streamlit turns a plain Python script into a web app: you write top-to-bottom
code, and Streamlit re-runs it on every interaction to paint the page. We reuse
the exact same retrieve/answer logic from the command-line version.

Run it with:  streamlit run app.py
"""
import streamlit as st

import config
from rag import get_client
from ask import load_index, retrieve, build_prompt

st.set_page_config(page_title="RAG Study Buddy", page_icon="🎓")
st.title("🎓 RAG Study Buddy")
st.caption("Ask anything about the 5-Day AI Agents course papers. Every answer is grounded in the PDFs, with page citations.")


@st.cache_resource  # load the model client + index once, not on every keystroke
def setup():
    client = get_client()
    embeddings, chunks = load_index()
    return client, embeddings, chunks


client, embeddings, chunks = setup()

# Keep the conversation in Streamlit's per-session memory so history shows up.
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask about the course papers...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the papers..."):
            top = retrieve(client, question, embeddings, chunks)
            prompt = build_prompt(question, top)
            answer = client.models.generate_content(
                model=config.GEN_MODEL, contents=prompt
            ).text.strip()
        st.markdown(answer)
        with st.expander("📄 Sources used"):
            for c in top:
                st.markdown(f"- **{c['source']}**, page {c['page']}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
