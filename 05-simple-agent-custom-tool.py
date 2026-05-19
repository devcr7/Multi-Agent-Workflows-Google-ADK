import asyncio
import requests
from google.adk.agents import Agent
from google.adk.models import LiteLlm
from google.adk.tools import FunctionTool
from google.adk.runners import InMemoryRunner
from dotenv import load_dotenv

load_dotenv()

# 1. Custom toolm to call Open-Meto API (no API key required)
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

# 2. Define agent with the tool
flight_agent = Agent(
    name="FlightAgent",
    description="Flight Agent with custom tool, use get_weather tool to fetch weather.",
    instruction="""
        You're a travel assistant.
        - If user asks about weather in a location (latitude, longitude), call get_weather tool.
        - Otherwise, respond appropriately.
        When returning weather, report temperature, wind speed, and other available data
    """,
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    tools=[weather_tool]
)

# 3. Setup runner and test
async def main():
    runner = InMemoryRunner(agent=flight_agent)
    user_query = "Get weather for Dubai. Latitude: 25.2048, Longitude: 55.2708"
    await runner.run_debug(user_query)

if __name__ == "__main__":
    asyncio.run(main())
