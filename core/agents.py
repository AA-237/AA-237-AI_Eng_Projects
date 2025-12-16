from langchain_community.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableWithMessageHistory
from tools.wikipedia_tool import make_wikipedia_tool
from tools.calculator_tool import calculator


def build_agent(llm, use_wikipedia=True):
    """
    Builds a simple tool-enabled agent for LangChain v0.3+.
    No initialize_agent. No AgentType.
    """

    tools = []

    # Add tools conditionally
    if use_wikipedia:
        tools.append(
            Tool(
                name="wikipedia_search",
                func=lambda q: make_wikipedia_tool()(q),
                description="Search Wikipedia and return relevant summary text.",
            )
        )

    tools.append(
        Tool(
            name="calculator",
            func=calculator,
            description="Evaluate basic or chained mathematical expressions.",
        )
    )

    # Bind LLM to tools
    llm_with_tools = llm.bind_tools(tools)

    # Simple prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system",
        "You are a helpful study assistant. Use tools only when needed. "
        "If a tool call is required, format your response correctly."),
        ("human", "{input}")
    ])

    chain = prompt | llm_with_tools
    return chain


def wrap_with_memory(agent_runnable, memory_factory):
    """
    Wraps an LLM runnable with memory using RunnableWithMessageHistory.
    """


    return RunnableWithMessageHistory(
        agent_runnable,
        memory_factory,
        input_messages_key="input",
        history_messages_key="history"
    )
