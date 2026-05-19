import asyncio
import requests
from google.adk.agents import LlmAgent, ParallelAgent
from google.adk.models import LiteLlm
from google.adk.tools import FunctionTool
from google.adk.runners import InMemoryRunner
from dotenv import load_dotenv

load_dotenv()

def get_weather(coords: dict) -> dict:
    """
    :param coords: {"latitude": float, "longitude": float}
    :return: JSON weather response
    """

    lat = coords.get("latitude")
    lon = coords.get("longitude")

    if lat is None or lon is None:
        return {"error": "latitude and longitude not provided"}

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current_weather": True
    }

    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return data

weather_tool = FunctionTool(get_weather)

flight_agent = LlmAgent(
    name="FlightAgent",
    description="Flight Agent with custom tool, use get_weather tool to fetch weather.",
    instruction="""
        You're a travel assistant.
        - If user asks about weather in a location (latitude, longitude), call get_weather tool.
        - For flight details, response based on your general knowledge; do not call external tools.
        - Otherwise, respond appropriately.
        When returning weather, report temperature, wind speed, and other available data
    """,
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    tools=[weather_tool],
    output_key="flight_agent_response"
)

sightseeing_agent = LlmAgent(
    name="SightseeingAgent",
    description="Sightseeing options for a destination.",
    instruction="""
        You're travel expert.
        Consider weather prediction or current weather based better sightseeing, but not limited to this.
        Based on the geographical latitude and longitude data you might have you can use the get_weather tool.
        Give the best options.
    """,
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    # Alternatively add google search tool
    tools=[weather_tool],
)

hotel_agent = LlmAgent(
    name="HotelAgent",
    description="Hotel options for a destination.",
    instruction="""
        You're a travel assistant.
        Based on the data you've you may suggest
    """,
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    # Alternatively add google search tool
)

parallel_agents = ParallelAgent(
    name="TravelPlannerAgent",
    sub_agents=[flight_agent, sightseeing_agent, hotel_agent],
    description="Fetch flight, sightseeing, and hotel info in parallel",
)

async def main():
    runner = InMemoryRunner(agent=parallel_agents)
    user_query = """
        Plan a trip to Paris.
        What's the current weather at latitude 48.8566 and longitude 2.35322?
        Also, find the top sightseeing spots and hotels.
    """
    await runner.run_debug(user_query)


if __name__ == "__main__":
    asyncio.run(main())