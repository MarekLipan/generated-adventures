"""The game master's chair over MCP: an agent takes jobs and answers them with
the server's tools. The `gm_chair` fixture is in tests/conftest.py."""

import asyncio

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from generated_adventures.core import game_log, llm
from generated_adventures.webapp import mcp_gm


class Answer(BaseModel):
    answer: str


async def test_an_agent_runs_a_job_through_the_tools(gm_chair):
    gm_chair.games.add("g1")
    assert "No job yet" in await mcp_gm.next_job(wait_seconds=0)
    with game_log.for_game("g1"):
        run = asyncio.create_task(
            llm.text_agent(Answer, role="game master").run("Is the gate open?")
        )

    brief = await mcp_gm.next_job(game_id="g1", wait_seconds=1)
    assert brief.startswith("Job 1 (game g1)") and "Is the gate open?" in brief
    with pytest.raises(ToolError, match="Field required"):
        await mcp_gm.answer(1, '{"reply": "No."}')
    assert "Accepted" in await mcp_gm.answer(1, '{"answer": "Barred shut."}')

    assert (await run).output.answer == "Barred shut."


async def test_leaving_the_chair_puts_its_jobs_back_for_the_next_agent(gm_chair):
    gm_chair.games.add("g1")
    with game_log.for_game("g1"):
        run = asyncio.create_task(
            llm.text_agent(Answer, role="game master").run("Is the gate open?")
        )
    await mcp_gm.next_job(wait_seconds=1)

    await mcp_gm.leave_chair()

    assert (await mcp_gm.next_job(wait_seconds=1)).startswith("Job 1")
    await mcp_gm.answer(1, '{"answer": "Open."}')
    await run


async def test_every_chair_tool_is_listed():
    tools = {t.name for t in await mcp_gm.gm.list_tools()}
    assert tools == {"next_job", "use_tool", "answer", "leave_chair"}
