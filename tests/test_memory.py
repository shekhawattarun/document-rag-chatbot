"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_memory.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests conversation memory operations including add, retrieve, recent
    history, and clear.
===============================================================================
"""
from app.memory.chat_memory import Memory


def test_memory_add_and_get():
    memory = Memory()
    memory.add("c1", "user", "hello")
    memory.add("c1", "assistant", "hi")

    messages = memory.get("c1")

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["content"] == "hi"


def test_memory_recent_returns_latest_messages():
    memory = Memory()
    memory.add("c1", "user", "one")
    memory.add("c1", "assistant", "two")
    memory.add("c1", "user", "three")

    recent = memory.recent("c1", 2)

    assert [x["content"] for x in recent] == ["two", "three"]


def test_memory_clear():
    memory = Memory()
    memory.add("x", "user", "hello")
    memory.clear("x")
    assert memory.get("x") == []
