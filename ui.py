"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : ui.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Provides the Streamlit user interface for uploading documents, starting conversations, asking questions, and viewing retrieved source citations.

Project Flow:
    Document Upload -> Text Extraction/OCR -> Chunking -> Embeddings ->
    FAISS Vector Store -> Top-K Retrieval -> Grounded LLM Response ->
    Source Citations

Notes:
    This module is part of the initial reference implementation of the
    Document-Aware AI Chatbot. The solution is designed to answer questions
    using retrieved evidence from uploaded documents rather than relying on
    unsupported external knowledge.
===============================================================================
"""

from uuid import uuid4
import requests
import streamlit as st

API = "http://localhost:8000"

st.set_page_config(page_title="Document RAG", page_icon="📚", layout="wide")
st.title("📚 Document-Aware AI Chatbot")
st.caption("PDF • DOCX • TXT • IMAGE | Local RAG with citations")

if "cid" not in st.session_state:
    st.session_state.cid = str(uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    api = st.text_input("FastAPI URL", API).rstrip("/")
    st.write("Conversation:", st.session_state.cid[:8])

    if st.button("New conversation", use_container_width=True):
        st.session_state.cid = str(uuid4())
        st.session_state.messages = []
        st.rerun()

    files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if st.button("Ingest", disabled=not files, use_container_width=True):
        payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in files
        ]
        try:
            with st.spinner("Chunking and embedding..."):
                r = requests.post(f"{api}/api/documents/upload", files=payload, timeout=300)
            if r.ok:
                d = r.json()
                st.success(f"Indexed {d['total_chunks']} chunks.")
                for x in d["uploaded"]:
                    st.write(f"• {x['filename']}: {x['chunks_added']} chunks")
            else:
                st.error(r.text)
        except requests.RequestException as e:
            st.error(str(e))

    if st.button("List documents", use_container_width=True):
        try:
            r = requests.get(f"{api}/api/documents", timeout=30)
            for d in r.json():
                st.write(f"• {d['filename']} ({d['chunk_count']} chunks)")
        except requests.RequestException as e:
            st.error(str(e))

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    page = f", page {s['page']}" if s["page"] is not None else ""
                    st.markdown(
                        f"**Source {s['rank']}: {s['document']}{page}**  \n"
                        f"Score: `{s['score']}`"
                    )
                    st.caption(s["excerpt"])

question = st.chat_input("Ask a question from your documents")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving evidence..."):
                r = requests.post(
                    f"{api}/api/chat/query",
                    json={"question": question, "conversation_id": st.session_state.cid},
                    timeout=180,
                )
            if not r.ok:
                st.error(r.text)
            else:
                d = r.json()
                st.markdown(d["answer"])
                if d["sources"]:
                    with st.expander("Sources", expanded=True):
                        for s in d["sources"]:
                            page = f", page {s['page']}" if s["page"] is not None else ""
                            st.markdown(
                                f"**Source {s['rank']}: {s['document']}{page}**  \n"
                                f"Score: `{s['score']}`"
                            )
                            st.caption(s["excerpt"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": d["answer"], "sources": d["sources"]}
                )
        except requests.RequestException as e:
            st.error(str(e))
