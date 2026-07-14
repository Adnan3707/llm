import json
from api_call import custom_generation_with_prompts

system_template= """You are an AI assistant for FlightAI.

        You have access to the following function:

        Function Name: get_ticket_price

        Description:
        Returns the price of a return ticket for a destination city.

        Parameters:
        {
            "destination_city": "<city name>"
        }

        Rules:
        1. If the user's request requires the ticket price, DO NOT answer directly.
        2. Instead, respond ONLY with valid JSON in the following format:

        {
            "tool_call": true,
            "function": "get_ticket_price",
            "arguments": {
                "destination_city": "<city>"
            }
        }

        3. If no function is required, answer the user normally.
        4. Do not include explanations, markdown, or code fences when returning JSON.
        5. Always return valid JSON when requesting a function call.
        6.Intract normally if the user's request is not related to the ticket price."""
system=''
def get_ticket_price(city):
    data =  {
        'Paris':'$299',
        'Italy':'$199'
    }
    return data[city]

def Chat():
    user_input=input('Hi How can i help you today');
    response = custom_generation_with_prompts(system_template, user_input)
    print(response)
    data = json.loads(response)
    print(data)

    if data.get("tool_call"):
        city = data["arguments"]["destination_city"]
        result = get_ticket_price(city)
        print(result)
    else:
        print(response)
Chat()