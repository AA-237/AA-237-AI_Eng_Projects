from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

from core.model import get_chat_llm
from core.memory import get_buffer_memory, get_summary_memory


# ----------------------------
# Tutor Chat Chain (Buffer Memory)
# ----------------------------
def build_tutor_chain():
    """
    Tutor Chat with full conversation history.
    Uses buffer memory to remember everything.
    """
    llm = get_chat_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful study tutor. Be clear and explain concepts well."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    # Wrap with message history
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_buffer_memory,
        input_messages_key="question",
        history_messages_key="history",
    )

    return chain_with_history


# ----------------------------
# Document Q&A Chain (Summary Memory)
# ----------------------------
def build_doc_qa_chain():
    """
    Document Q&A with summarized conversation history.
    Uses summary memory to compact long conversations.
    """
    llm = get_chat_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert on the uploaded document. "
            "Answer questions concisely based on the document and conversation history."
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    # Wrap with message history (using summary memory)
    chain_with_history = RunnableWithMessageHistory(
        chain,
        lambda session_id: get_summary_memory(llm, session_id),
        input_messages_key="question",
        history_messages_key="history",
    )

    return chain_with_history