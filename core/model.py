from langchain_ollama import ChatOllama


# Centralized function to get a configured ChatOllama instance
def get_chat_llm(model_name: str = "llama3.2", temperature: float = 0.0):

    return ChatOllama(model=model_name, temperature=temperature)
