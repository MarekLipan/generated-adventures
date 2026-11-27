"""The game master's chair over MCP: an agent such as Claude runs the game.

In a game whose game master is an agent, every game master's job comes here
instead of going to the text model: preparing an adventure, reading a player's action,
writing a scene, answering a question at the table, a recap (see core/chair.py).
Each job is the prompt the model would get and the schema of its reply; the game
checks the agent's reply exactly as it checks the model's. The agent sees the
plot, as the game master must, so this is a different server from the players'
seat, and AI companions' jobs never come here. Claude, when the game summons it
for a job, takes that job here too (core/claude_code.py).

It runs inside the web app (MCP over HTTP at /gm/mcp), because the jobs wait in
the engine's memory. Text only: no job carries a picture or a photo.
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from generated_adventures.mcp_pages import page
from generated_adventures.mcp_refusals import refusals
from generated_adventures.webapp.services import game_flow

gm = MCPServer(
    name="adventures-gm",
    title="Generated Adventures: the game master's chair",
    instructions=(
        "You are the game master of a tabletop adventure that people play in a "
        "browser. Call next_job, and keep calling it while the game goes on; "
        "a job you leave untouched for five minutes goes to the next agent. "
        "(Summoned for one job, take that one, answer it and stop.) A long job "
        "comes in parts: read them all with next_job(job=..., part=...). "
        "Each job is one thing the "
        "game master writes (an adventure, a scene, an answer to a player, a "
        "recap) with its prompt and the JSON schema of the reply. Follow the "
        "prompt and answer with answer. A reply that doesn't fit the schema is "
        "sent back with what to fix; a scene that breaks the plot rules comes "
        "back as a follow-up job. A scene may offer dice through use_tool: roll "
        "when an outcome is uncertain and play the result as it falls. Call "
        "leave_chair when you stop."
    ),
)
WORK = ToolAnnotations(read_only_hint=False, open_world_hint=False)


@gm.tool(annotations=WORK)
@refusals
async def next_job(
    game_id: str | None = None, wait_seconds: int = 30, job: int = 0, part: int = 1
) -> str:
    """Take the next job of any game an agent runs, or of game_id only, waiting
    up to wait_seconds (300 at most) for one; or take job, the one you were
    summoned for. A long job comes in parts: with job and part, read part
    number part of a job you took. While nobody has game_id open, says the
    table is closed."""
    if part > 1:
        if not job:
            raise ValueError("Give the job whose part you want")
        brief = game_flow.gm_chair().brief(job)
    else:
        taken = await game_flow.gm_chair().next_job(game_id, wait_seconds, job)
        if taken is None and game_id and game_flow.table_closed(game_id):
            return game_flow.TABLE_CLOSED
        if taken is None:
            return "No job yet: the players are thinking. Call next_job again."
        job, brief = taken.id, taken.brief()
    return page(brief, part, f"next_job(job={job}, part={{part}})")


@gm.tool(annotations=WORK)
@refusals
async def use_tool(job: int, tool: str, arguments: dict) -> str:
    """Use one of the tools a job offers, such as a hidden check, and get its
    result before you answer."""
    return await game_flow.gm_chair().use_tool(job, tool, arguments)


@gm.tool(annotations=WORK)
@refusals
async def answer(job: int, reply: str) -> str:
    """Hand in a job's reply: JSON matching the job's schema. A reply that
    doesn't match comes back with what to fix."""
    game_flow.gm_chair().answer(job, reply)
    return "Accepted. Call next_job for the next one."


@gm.tool(annotations=WORK)
@refusals
async def leave_chair() -> str:
    """Stand up. Jobs you took and haven't answered go back for the next agent."""
    game_flow.gm_chair().leave()
    return "You left the game master's chair; your open jobs wait for the next agent."
