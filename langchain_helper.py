from langchain_ollama import OllamaLLM, ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

def generate_pet_name(animal_type, pet_color):
    model = OllamaLLM(model="llama3.2", temperature=0.7)

    prompt_template = PromptTemplate(
        input_variables=["animal_type", "pet_color"],
        template=(
            "I have a {animal_type} pet and I want a cool name for it. "
            "It has a {pet_color} color"
            "Please suggest five names for the pet. it should be creative and fun."
            "Just return the names with number prefixes, without any additional text."
        ),
    )

    parser = StrOutputParser()

    chain = prompt_template | model | parser

    response = chain.invoke({"animal_type": animal_type, "pet_color": pet_color})
    return response

@tool
def multiply_numbers(x: float, y: float) -> float:
    """Multiply two numbers and return the result."""
    return x * y

def pretty_print_agent_result(result):
    print("\n===== AGENT RUN SUMMARY =====")

    # Final model message
    if getattr(result, "content", None):
        print("\n🧠 Final Model Message:")
        print(result.content)

    # Tool calls
    tool_calls = getattr(result, "tool_calls", None)
    if tool_calls:
        print("\n🛠️ Tools Used:")
        for i, tc in enumerate(tool_calls, start=1):
            print(f"\n--- Tool Call #{i} ---")
            print(f"Tool: {tc['name']}")
            print(f"Args: {tc['args']}")

    # Metadata
    meta = getattr(result, "response_metadata", None)
    if meta:
        print("\n📊 Metadata:")
        for k, v in meta.items():
            print(f"{k}: {v}")

    print("\n=============================\n")

def langchain_agent():
    model = ChatOllama(model="llama3.2", temperature=0)
    
    wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    
    agent = model.bind_tools([wiki, multiply_numbers])
    
    result= agent.invoke(
        "Find the average age of a dog using Wikipedia."
        "Then multiply the highest age by 3."
    )
    pretty_print_agent_result(result)


if __name__ == "__main__":
    langchain_agent()
    # print(generate_pet_name("cat", "white"))