import asyncio
from google.adk.agents import Agent
from google.adk.models import LiteLlm
from google.adk.runners import InMemoryRunner
from dotenv import load_dotenv

load_dotenv()

flight_agent = Agent(
    name="FlightAgent",
    description="Tell me optional route between flights",
    model=LiteLlm(model="groq/llama-3.3-70b-versatile")
)

# Run the agent using InMemoryRunner
async def main():
    runner = InMemoryRunner(agent=flight_agent)
    await runner.run_debug("How many layovers are there between Mumbai and Dubai?")

if __name__ == "__main__":
    asyncio.run(main())