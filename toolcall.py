import json
from api_call import custom_generation_with_prompts
# Simulated API call (replace with real logic)
def fetch_api_data():
    return {"cities": ["London", "Paris", "Tokyo"]}

 
# Tool function to fetch a price if unknown
def get_ticket_price(city):
    prices = {"tokyo": "$1400", "berlin": "$499","paris": "$899"}
    return f"The price to {city} is {prices.get(city.lower(), 'unknown')}."

# Simulate LLM tool call decision
def llm_tool_call(city):
    system_msg = """
        You are a flight price database.

        Your job is to answer ONLY using the data provided below.

        Database (JSON):
        [
            {
                "city": "Berlin",
                "price": "$100"
            },
            {
                "city": "Islamabad",
                "price": "$200"
            }
        ]

        Rules:
        1. If the requested city exists in the database, return ONLY the price.
        2. If the city does not exist, return ONLY:
        false
        3. Do not guess or make up prices.
        4. Do not explain your answer.
        5. Output must be either a price (e.g. "$100") or the word `false`.
        """
    response = custom_generation_with_prompts(system_msg,city)
    print(f"LLM requested ticket price for: {city}")
    return response

# Main flow
def main():
    # Step 1: Fetch API data (just showing available cities)
    data = fetch_api_data()
    print("Available cities:", data["cities"])

    # Step 2: Ask user for city
    city = input("Which city do you want the ticket price for? ")

    # Step 3: Check if we know the price or need a tool call
    city_lower = city.lower()
    answer = llm_tool_call(city)
    if answer.lower() == "false":
        print("LLM doesn't know. Calling tool...")
        result = get_ticket_price(city_lower)
        print(result)
    else:
        print(f"LLM knows the price: {answer}")

if __name__ == "__main__":
    main()