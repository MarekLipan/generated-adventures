"""Text agents with tools: the model calls a function, then answers in the schema."""

import random
from collections.abc import Callable

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile

from generated_adventures.core import llm
from generated_adventures.core.config import settings


class Roll(BaseModel):
    die: str
    result: int


def _rolls() -> tuple[list[int], Callable[[int], int]]:
    rolled: list[int] = []

    def roll_dice(sides: int) -> int:
        """Roll one die with this many sides and return the result."""
        rolled.append(random.randint(1, sides))
        return rolled[-1]

    return rolled, roll_dice


async def test_the_model_calls_a_tool_then_answers_with_its_result(
    monkeypatch, isolated_logs
):
    seen_tools = []

    def model(messages, info):
        seen_tools.append([t.name for t in info.function_tools])
        returned = [
            p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)
        ]
        if not returned:
            return ModelResponse(parts=[ToolCallPart("roll_dice", {"sides": 10})])
        return ModelResponse(
            parts=[TextPart(f'{{"die": "d10", "result": {returned[0].content}}}')]
        )

    fake = FunctionModel(model, profile=ModelProfile(supports_json_schema_output=True))
    monkeypatch.setattr(llm, "get_text_model", lambda: fake)
    rolled, roll_dice = _rolls()

    result = await llm.text_agent(Roll, tools=[roll_dice], role="game master").run(
        "Roll a d10."
    )

    assert seen_tools == [["roll_dice"], ["roll_dice"]]
    assert result.output == Roll(die="d10", result=rolled[0])
    log = (isolated_logs / "no-game.log").read_text(encoding="utf-8")
    assert "roll_dice({'sides': 10})" in log  # the tool call is in the game log


@pytest.mark.live
async def test_gemini_calls_a_tool_and_answers_in_the_schema():
    """Gemini 3 needs its thought signatures echoed on a tool-call turn."""
    if not settings.GOOGLE_API_KEY:
        pytest.skip("GOOGLE_API_KEY is not set")
    rolled, roll_dice = _rolls()
    agent = llm.text_agent(Roll, tools=[roll_dice], role="game master")

    result = await llm.call_with_retries(
        agent.run, "Roll a d10 with the roll_dice tool and report what it rolled."
    )

    assert rolled, "the model never called the tool"
    assert result.output.result == rolled[-1]
