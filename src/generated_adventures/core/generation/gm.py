"""The game master answers a player's question between scenes.

It knows the plot (WORLD STATE), so the prompt rules are the same as for a scene:
say what the hero could perceive or know, and never confirm a secret that isn't
out. The answer is canon: the next scene gets it and must keep to it.
"""

from pydantic import BaseModel, Field

from ..llm import call_with_retries, text_agent
from ..models import TableTalk
from ..prompts import build_gm_answer_prompt


class GMAnswer(BaseModel):
    answer: str = Field(
        ..., description="One to three sentences, as the game master at the table"
    )


async def answer_question(
    hero_name: str,
    question: str,
    scene_text: str,
    world_state: str,
    table_talk: list[TableTalk],
) -> str:
    agent = text_agent(GMAnswer, role="game master")
    result = await call_with_retries(
        agent.run,
        build_gm_answer_prompt(
            hero_name, question, scene_text, world_state, table_talk
        ),
    )
    return result.output.answer.strip()
