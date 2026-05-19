from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai.types import Content, Part
import asyncio
from dotenv import load_dotenv

load_dotenv()

# 1. Create agent - optionally give it a memory-tool for recall

flight_agent = LlmAgent(
    name="FlightAgent",
    description="""
        Your departure city is {departure}.
        Tell me the optimal route between flights
    """,
    model=LiteLlm(model="groq/llama-3.3-70b-versatile"),
    tools=[PreloadMemoryTool()]
)

# 2. Create runner (it creates its own in-memory services)
runner = InMemoryRunner(agent=flight_agent, app_name="agents")

async def run_dialogue():
    # First session: user gives some info
    session_id = "session_1"

    # Create the session first
    await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id="user1",
        session_id=session_id)

    print(f"User: I'm travelling to Dubai from Mumbai.")
    content = Content(
        role="user",
        parts=[
            Part(text="I'm travelling to Dubai from Mumbai.")
        ])

    async for event in runner.run_async(user_id="user1", session_id=session_id, new_message=content):
        # Check if event has content and is from the agent (not user)
        if event.content and event.content.parts and event.author != "user":
            for part in event.content.parts:
                if part.text:
                    print(f"Agent: {part.text}")

    # After conversation, save to memory
    session = await runner.session_service.get_session(
        app_name=runner.app_name,
        user_id="user1",
        session_id=session_id
    )
    await runner.memory_service.add_session_to_memory(session)

    print("\n")
    print(f"User: Where am I travelling?")
    content = Content(
        role="user",
        parts=[
            Part(text="Where am I travelling?")
        ])

    async for event in runner.run_async(user_id="user1", session_id=session_id, new_message=content):
        # Check if event has content and is from the agent (not user)
        if event.content and event.content.parts and event.author != "user":
            for part in event.content.parts:
                if part.text:
                    print(f"Agent: {part.text}")

asyncio.run(run_dialogue())