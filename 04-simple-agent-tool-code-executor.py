import asyncio
from google.adk.agents import Agent
from google.adk.models import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.code_executors import  BuiltInCodeExecutor
from dotenv import load_dotenv

load_dotenv()

flight_agent = Agent(
    name="FlightAgent",
    description="Finds flight options or compute flight-related data using code execution.",
    instruction="""
        You are a flight-helper agent.
        If the user wants you to perform computation (e.g., calculate flight duration, time difference, price conversations, etc.),
        generate Python code inside ```python ...``` blocks.
        The code will be executed automatically and results returned.
    """,
    model=LiteLlm(model="groq/compound"),
    code_executor=BuiltInCodeExecutor(),
)

async def main():
    runner = InMemoryRunner(agent=flight_agent)

    user_query = "Calculate how many hours between 2025-12-15 10:00 UTC and 2025-12-16 02:00 UTC (light duration test)."
    await runner.run_debug(user_query)

if __name__ == "__main__":
    asyncio.run(main())