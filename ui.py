"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : ui.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Streamlit UI for the Document-Aware RAG chatbot.

Conversation UX:
    - Main page shows only the active chat.
    - Sidebar shows:
        1. Conversation ID input
        2. Load / New controls
        3. Clear Conversation
        4. Active Conversation ID
        5. Previous Conversation IDs
    - Loading a previous ID restores its backend history into the normal chat.
    - Clearing a conversation:
        * deletes backend history,
        * clears the current UI messages,
        * removes that ID from Previous Conversation IDs,
        * creates a fresh active conversation ID.

Important:
    Previous conversation IDs are tracked in the current Streamlit browser
    session. Backend conversation messages are currently stored in FastAPI RAM
    and are lost if the FastAPI process restarts.
===============================================================================
"""

from uuid import uuid4

import requests
import streamlit as st


DEFAULT_API = "http://localhost:8000"
REQUEST_TIMEOUT = 30
UPLOAD_TIMEOUT = 300
CHAT_TIMEOUT = 180


st.set_page_config(
    page_title="Document RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document-Aware AI Chatbot")
st.caption(
    "PDF • DOCX • TXT • IMAGE | Local RAG with Chat History and Citations"
)


if "cid" not in st.session_state:
    st.session_state.cid = str(uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "previous_conversation_ids" not in st.session_state:
    st.session_state.previous_conversation_ids = []


def normalize_backend_messages(messages: list[dict]) -> list[dict]:
    normalized = []

    for message in messages:
        role = message.get("role")
        content = message.get("content", "")

        if role not in {"user", "assistant"}:
            continue

        normalized.append(
            {
                "role": role,
                "content": content,
                "sources": message.get("sources", []),
            }
        )

    return normalized


def load_conversation(
    api: str,
    conversation_id: str,
) -> tuple[bool, str]:
    conversation_id = conversation_id.strip()

    if not conversation_id:
        return False, "Please enter a conversation ID."

    old_active_id = st.session_state.cid

    try:
        response = requests.get(
            f"{api}/api/chat/history/{conversation_id}",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        payload = response.json()
        messages = normalize_backend_messages(
            payload.get("messages", [])
        )

        if (
            old_active_id
            and old_active_id != conversation_id
            and old_active_id not in st.session_state.previous_conversation_ids
        ):
            st.session_state.previous_conversation_ids.insert(
                0,
                old_active_id,
            )

        st.session_state.previous_conversation_ids = [
            cid
            for cid in st.session_state.previous_conversation_ids
            if cid != conversation_id
        ]

        st.session_state.cid = conversation_id
        st.session_state.messages = messages

        return True, f"Loaded {len(messages)} message(s)."

    except requests.RequestException as exc:
        return False, f"Could not load conversation: {exc}"


def clear_conversation(
    api: str,
    conversation_id: str,
) -> tuple[bool, str]:
    """
    Delete the conversation from backend memory, remove its ID from the
    previous-conversation list, clear UI messages, and create a new active ID.
    """
    conversation_id = conversation_id.strip()

    if not conversation_id:
        return False, "No conversation ID is available to clear."

    try:
        response = requests.delete(
            f"{api}/api/chat/history/{conversation_id}",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        st.session_state.previous_conversation_ids = [
            cid
            for cid in st.session_state.previous_conversation_ids
            if cid != conversation_id
        ]

        st.session_state.messages = []
        st.session_state.cid = str(uuid4())

        return True, f"Conversation {conversation_id} cleared."

    except requests.RequestException as exc:
        return False, f"Could not clear conversation: {exc}"


def start_new_conversation() -> None:
    old_id = st.session_state.cid

    if (
        old_id
        and old_id not in st.session_state.previous_conversation_ids
    ):
        st.session_state.previous_conversation_ids.insert(
            0,
            old_id,
        )

    st.session_state.cid = str(uuid4())
    st.session_state.messages = []


def render_sources(
    sources: list[dict],
    expanded: bool = False,
) -> None:
    if not sources:
        return

    with st.expander("Sources", expanded=expanded):
        for source in sources:
            page = (
                f", page {source['page']}"
                if source.get("page") is not None
                else ""
            )

            rank = source.get("rank", "?")
            document = source.get("document", "Unknown document")
            score = source.get("score", "N/A")
            chunk_id = source.get("chunk_id", "N/A")
            excerpt = source.get("excerpt", "")

            st.markdown(
                f"**Source {rank}: {document}{page}**  \n"
                f"Similarity score: `{score}`  \n"
                f"Chunk ID: `{chunk_id}`"
            )

            if excerpt:
                st.caption(excerpt)


with st.sidebar:
    st.header("RAG Controls")

    api = st.text_input(
        "FastAPI URL",
        value=DEFAULT_API,
    ).rstrip("/")

    st.divider()
    st.subheader("Conversation")

    conversation_input = st.text_input(
        "Conversation ID",
        value=st.session_state.cid,
        help=(
            "Paste a previous conversation ID here and click Load "
            "to restore its chat history."
        ),
    )

    col_load, col_new = st.columns(2)

    with col_load:
        if st.button(
            "Load",
            use_container_width=True,
        ):
            ok, message = load_conversation(
                api,
                conversation_input,
            )

            if ok:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    with col_new:
        if st.button(
            "New",
            use_container_width=True,
        ):
            start_new_conversation()
            st.rerun()

    if st.button(
        "Clear Conversation",
        use_container_width=True,
    ):
        old_id = st.session_state.cid

        ok, message = clear_conversation(
            api,
            old_id,
        )

        if ok:
            st.success(message)
            st.rerun()
        else:
            st.error(message)

    st.markdown("**Active Conversation ID**")
    st.code(
        st.session_state.cid,
        language=None,
    )

    st.markdown("**Previous Conversation IDs**")

    previous_ids = [
        cid
        for cid in st.session_state.previous_conversation_ids
        if cid != st.session_state.cid
    ]

    if previous_ids:
        for number, cid in enumerate(previous_ids, start=1):
            st.caption(f"{number}.")
            st.code(
                cid,
                language=None,
            )
    else:
        st.caption("No previous conversations yet.")

    st.divider()
    st.subheader("Documents")

    files = st.file_uploader(
        "Upload documents",
        type=[
            "pdf",
            "docx",
            "txt",
            "png",
            "jpg",
            "jpeg",
        ],
        accept_multiple_files=True,
    )

    if st.button(
        "Ingest Documents",
        disabled=not files,
        use_container_width=True,
    ):
        payload = [
            (
                "files",
                (
                    file.name,
                    file.getvalue(),
                    file.type or "application/octet-stream",
                ),
            )
            for file in files
        ]

        try:
            with st.spinner(
                "Extracting, chunking, embedding and indexing..."
            ):
                response = requests.post(
                    f"{api}/api/documents/upload",
                    files=payload,
                    timeout=UPLOAD_TIMEOUT,
                )

            if response.ok:
                data = response.json()

                st.success(
                    f"Indexed {data['total_chunks']} total chunk(s)."
                )

                for item in data["uploaded"]:
                    replacement_text = (
                        " (replaced existing)"
                        if item.get("replacement")
                        else ""
                    )

                    st.write(
                        f"• {item['filename']}: "
                        f"{item['chunks_added']} chunk(s)"
                        f"{replacement_text}"
                    )
            else:
                st.error(response.text)

        except requests.RequestException as exc:
            st.error(f"Document upload failed: {exc}")

    if st.button(
        "List Indexed Documents",
        use_container_width=True,
    ):
        try:
            response = requests.get(
                f"{api}/api/documents",
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()

            documents = response.json()

            if not documents:
                st.info("No documents are currently indexed.")
            else:
                for document in documents:
                    st.write(
                        f"• {document['filename']} "
                        f"({document['chunk_count']} chunks)"
                    )

        except requests.RequestException as exc:
            st.error(f"Could not list documents: {exc}")

    if st.button(
        "Clear Indexed Documents",
        use_container_width=True,
    ):
        try:
            response = requests.delete(
                f"{api}/api/documents",
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()

            st.success("Indexed documents cleared.")

        except requests.RequestException as exc:
            st.error(f"Could not clear documents: {exc}")


st.subheader("Chat")
st.caption(
    f"Active Conversation: `{st.session_state.cid}`"
)

if not st.session_state.messages:
    st.info(
        "No messages in this conversation yet. "
        "Upload documents and ask a question."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            render_sources(
                message.get("sources", []),
                expanded=False,
            )


question = st.chat_input(
    "Ask a question using the uploaded documents"
)

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
            "sources": [],
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Embedding query, retrieving evidence and generating answer..."
            ):
                response = requests.post(
                    f"{api}/api/chat/query",
                    json={
                        "question": question,
                        "conversation_id": st.session_state.cid,
                    },
                    timeout=CHAT_TIMEOUT,
                )

            if not response.ok:
                st.error(response.text)

            else:
                data = response.json()

                answer = data["answer"]
                sources = data.get("sources", [])

                st.markdown(answer)

                render_sources(
                    sources,
                    expanded=False,
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

                st.rerun()

        except requests.RequestException as exc:
            st.error(f"Chat request failed: {exc}")
