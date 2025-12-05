import ollama 
import json
import requests
import os
from dotenv import load_dotenv

load_dotenv()

#  Defining function that can be called by llm
def get_weather(city: str) -> dict:
    """
    fetches weather data for a city from OpenWeatherMap API
    """
    
    API_KEY = os.getenv("OPEN_WEATHER_API_KEY")
    
    if not API_KEY:
        return {"error": "API key not found. Please set OPEN_WEATHER_API_KEY in your .env file"}
    
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            # OpenWeatherMap API structure (not wttr.in)
            temp_c = data['main']['temp']
            temp_f = temp_c * 9/5 + 32
            
            return {
                "city": data["name"],
                "temperature": f"{temp_c}°C / {temp_f:.1f}°F",
                "condition": data["weather"][0]["description"],
                "humidity": f"{data['main']['humidity']}%",
                "wind_speed": f"{data['wind']['speed']} m/s",
                "feels_like": f"{data['main']['feels_like']}°C"
            }
        else: 
            return {"error": f"Failed to fetch weather data for {city}. Status code: {response.status_code}"}    
    except Exception as e:
        return {"error": str(e)}

#  Available function that the LLM can call
available_functions = {
    "get_weather": get_weather
}

#  Tool Definition (The JSON Schema for the LLM)

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather information for a specific city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get weather for"
                    }
                },
                "required": ["city"]
            }
        }
    }
]

def weather_agent(user_message: str):
    
    messages = [
        {
            "role": "system",
            "content": """You are a helpful weather assistant. You can check weather for cities using the get_weather function.

            IMPORTANT: Only call the get_weather function when the user explicitly asks about weather, temperature, climate, or weather conditions in a specific location.

            DO NOT call get_weather for:
            - Greetings (hello, hi, how are you)
            - General questions
            - Non-weather related queries

            If the user is not asking about weather, respond conversationally without using any functions."""
        },
        {
            "role": "user",
            "content": user_message
        }
    ]
    
    print(f"User: {user_message}\n")
    
    response = ollama.chat(
        model ="llama3.2",
        messages=messages,
        tools=tools
    )
    
    #  check if model want to make a function call
    if response["message"].get("tool_calls"):
        messages.append(response["message"]) #add model's response to messages
        
        for total_call in response["message"]["tool_calls"]:
            function_name = total_call["function"]["name"]
            arguments = total_call["function"]["arguments"]
            
            print(f"🔧 Calling function: {function_name}")
            print(f"📝 Arguments: {json.dumps(arguments, indent=2)}\n")
            
            #  run the function
            if function_name in available_functions:
                function_result = available_functions[function_name](**arguments)
                print("------------------------------")
                print(f"📊 Function result: {json.dumps(function_result, indent=2)}\n")
                
                # add function result to messages
                messages.append({
                    "role": "tool",
                    "content": json.dumps(function_result)
                })
                
                #  get final response from model with function result
            final_response = ollama.chat(
                model="llama3.2",
                messages=messages
            )
            
            print(f"Assistant: {final_response['message']['content']}")
            return final_response['message']['content']
        else:
            #  No function call needed 
            print(f"Assistant: {response['message']['content']}")
            return response['message']['content']

if __name__ == "__main__":
    
    print("=" * 60)
    print("🌤️  WEATHER AGENT - Powered by Ollama & Llama3.2")
    print("=" * 60)
    print("Ask me about the weather in any city!")
    print("Type 'quit', 'exit', or 'q' to stop.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q', '']:
                print("\n👋 Goodbye! Stay weather-aware!")
                break
            
            weather_agent(user_input)
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Stay weather-aware!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")
    
    #     example user input
    #     "What's the weather like in Yaounde?",
    #     "Tell me about the weather in Bamenda and Douala",
    #     "What should I wear in Yaounde today?",
    #     "Hello! How are you?"  # This should NOT trigger function call
