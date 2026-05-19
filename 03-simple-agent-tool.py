import asyncio
from google.adk.agents import Agent
from google.adk.models import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools import google_search
from dotenv import load_dotenv

load_dotenv()

flight_agent = Agent(
    name="FlightAgent",
    description="Finds flight options for a destination and date.",
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    tools=[google_search]
)

async def main():
    runner = InMemoryRunner(agent=flight_agent)
    await runner.run_debug("Find me a flight to Paris next month under $500.")

if __name__ == "__main__":
    asyncio.run(main())

