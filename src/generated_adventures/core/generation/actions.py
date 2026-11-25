"""Reading a player's action before its scene is written (see core.knowledge.actions)."""

from ..knowledge.actions import ActionReading
from ..llm import call_with_retries, text_agent
from ..prompts import build_action_reading_prompt


async def read_action(action: str, catalog: str) -> ActionReading:
    """What the action takes for granted, with names from ``catalog``."""
    agent = text_agent(ActionReading, role="game master")
    result = await call_with_retries(
        agent.run, build_action_reading_prompt(action, catalog)
    )
    return result.output
