from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage
from langchain_core.messages import SystemMessage

from typing import List


class SimpleBufferMemory(BaseChatMessageHistory):
    """
    Stores the full chat history in memory.
    Replacement for ConversationBufferMemory.
    """

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.messages: List[BaseMessage] = []

    def add_messages(self, messages: List[BaseMessage]) -> None:
        """Add messages to the store"""
        self.messages.extend(messages)

    def clear(self) -> None:
        """Clear all messages"""
        self.messages = []

    @property
    def messages_list(self) -> List[BaseMessage]:
        """Return all messages"""
        return self.messages


class SimpleSummaryMemory(BaseChatMessageHistory):
    """
    Summarizes older messages using the LLM.
    Replacement for ConversationSummaryMemory.
    """

    def __init__(self, llm, session_id: str = "default", max_token_limit: int = 2000):
        self.llm = llm
        self.session_id = session_id
        self.summary = ""
        self.messages: List[BaseMessage] = []
        self.max_token_limit = max_token_limit

    def add_messages(self, messages: List[BaseMessage]) -> None:
        """Add messages and summarize if needed"""
        self.messages.extend(messages)
        self._summarize_if_needed()

    def _summarize_if_needed(self):
        """When buffer gets long, generate a summary."""
        if len(self.messages) >= 6:
            
            text = "\n".join([f"{m.__class__.__name__}: {m.content}" for m in self.messages])
            prompt = f"Summarize this conversation concisely:\n\n{text}"
            
            result = self.llm.invoke(prompt)
            self.summary += result.content + "\n"
            self.messages = []  # Clear old messages

    def clear(self) -> None:
        """Clear all messages and summary"""
        self.messages = []
        self.summary = ""

    @property
    def messages_list(self) -> List[BaseMessage]:
        """Return summary + recent messages"""
        
        result = []
        if self.summary:
            result.append(SystemMessage(content=f"Previous conversation summary:\n{self.summary}"))
        result.extend(self.messages)
        return result


# Store for managing multiple sessions
_memory_store = {}


def get_buffer_memory(session_id: str) -> SimpleBufferMemory:
    """Factory function for buffer memory with session management"""
    if session_id not in _memory_store:
        _memory_store[session_id] = SimpleBufferMemory(session_id)
    return _memory_store[session_id]


def get_summary_memory(llm, session_id: str) -> SimpleSummaryMemory:
    """Factory function for summary memory with session management"""
    if session_id not in _memory_store:
        _memory_store[session_id] = SimpleSummaryMemory(llm, session_id)
    return _memory_store[session_id]


def clear_memory(session_id: str):
    """Clear memory for a specific session"""
    if session_id in _memory_store:
        del _memory_store[session_id]