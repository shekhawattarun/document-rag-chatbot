"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/memory/chat_memory.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Maintains lightweight in-memory conversation history for follow-up
    questions. Logging records conversation lifecycle and message counts while
    intentionally avoiding message content.

Project Flow:
    User Question -> Conversation Context -> Retrieval -> LLM Response ->
    Updated Conversation Memory
===============================================================================
"""
from collections import defaultdict

from app.core.logging import get_logger


logger = get_logger(__name__)


class Memory:
    def __init__(self):
        self.data = defaultdict(list)

    def add(self, cid: str, role: str, content: str):
        self.data[cid].append({"role": role, "content": content})
        logger.info(
            "Conversation message stored | conversation_id=%s | role=%s | message_count=%s",
            cid,
            role,
            len(self.data[cid]),
        )

    def get(self, cid: str):
        messages = list(self.data[cid])
        logger.info(
            "Conversation history loaded | conversation_id=%s | message_count=%s",
            cid,
            len(messages),
        )
        return messages

    def recent(self, cid: str, n: int):
        messages = self.get(cid)[-n:]
        logger.info(
            "Recent conversation context selected | conversation_id=%s | selected=%s",
            cid,
            len(messages),
        )
        return messages

    def clear(self, cid: str):
        removed = len(self.data.get(cid, []))
        self.data.pop(cid, None)
        logger.info(
            "Conversation history cleared | conversation_id=%s | removed_messages=%s",
            cid,
            removed,
        )


_memory = Memory()


def memory():
    return _memory
