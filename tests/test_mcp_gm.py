"""The game master's chair over MCP: an agent takes jobs and answers them with
the server's tools. The `gm_chair` fixture is in tests/conftest.py."""

import asyncio

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from generated_adventures.core import llm
from generated_adventures.webapp import mcp_gm


class Answer(BaseModel):
    answer: str


async def test_an_agent_runs_a_job_through_the_tools(gm_chair):
    assert "No job yet" in await mcp_gm.next_job(wait_seconds=0)  # sits down
    run = asyncio.create_task(
        llm.text_agent(Answer, role="game master").run("Is the gate open?")
    )

    brief = await mcp_gm.next_job(wait_seconds=1)
    assert brief.startswith("Job 1") and "Is the gate open?" in brief
    with pytest.raises(ToolError, match="Field required"):
        await mcp_gm.answer(1, '{"reply": "No."}')
    assert "Accepted" in await mcp_gm.answer(1, '{"answer": "Barred shut."}')

    assert (await run).output.answer == "Barred shut."


async def test_leaving_the_chair_hands_the_game_back(gm_chair):
    await mcp_gm.next_job(wait_seconds=0)
    assert gm_chair.occupied()
    await mcp_gm.leave_chair()
    assert not gm_chair.occupied()


async def test_every_chair_tool_is_listed():
    tools = {t.name for t in await mcp_gm.gm.list_tools()}
    assert tools == {"next_job", "use_tool", "answer", "leave_chair"}
