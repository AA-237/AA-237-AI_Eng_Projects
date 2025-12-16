from langchain_core.tools import tool

@tool
def calculator(expression: str) -> str:
    """
    Simple calculator tool. Keep input simple (e.g. "13 * 3").
    Returns a string to keep tool-calls human-readable.
    """
    try:
        # Caution: using eval only for simple expressions; in production use a real parser.
        result = eval(expression, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"
