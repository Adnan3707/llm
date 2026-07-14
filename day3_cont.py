import json
from api_call import custom_generation_with_prompts

system_template = """
    You are an AI assistant for FlightAI.

    You have access to the following function:

    Function Name: get_ticket_price

    Description:
    Returns the price of a return ticket for a destination city.

    Parameters:
    {
        "destination_city": "<city name>"
    }

    Rules:
    1. If the user needs a ticket price, return ONLY valid JSON:

    {
        "tool_call": true,
        "function": "get_ticket_price",
        "arguments": {
            "destination_city": "<city>"
        }
    }

    2. After the tool result is provided by the user, answer naturally.
    3. If no tool is required, answer normally.
    4. Never wrap JSON inside markdown.
    """

messages = []

def get_ticket_price(city):
    data = {
        "Paris": "$299",
        "Italy": "$199"
    }
    return data.get(city, "Price not found")


def Chat():

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            break

        messages.append({
            "role": "user",
            "content": user_input
        })

        while True:

            conversation = "\n".join(
                f"{m['role']}: {m['content']}" for m in messages
            )

            response = custom_generation_with_prompts(
                system_template,
                conversation
            )


            # Check if it's JSON (tool request)
            try:
                data = json.loads(response)

                if data.get("tool_call"):

                    city = data["arguments"]["destination_city"]

                    tool_result = get_ticket_price(city)

                    print(f"[TOOL] Price lookup for {city}: {tool_result}")

                    # Store assistant tool request
                    messages.append({
                        "role": "assistant",
                        "content": response
                    })

                    # Store tool response
                    messages.append({
                        "role": "tool",
                        "content": tool_result
                    })

                    # Ask LLM again
                    continue

            except json.JSONDecodeError:
                pass

            # Normal response
            print("\nAssistant:", response)

            messages.append({
                "role": "assistant",
                "content": response
            })

            break


Chat()