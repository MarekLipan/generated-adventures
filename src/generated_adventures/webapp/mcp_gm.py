"""The game master's chair over MCP: an agent such as Claude runs the game.

While an agent sits in the chair, every game master's job comes here instead of
going to the text model: preparing an adventure, reading a player's action,
writing a scene, answering a question at the table, a recap (see core/chair.py).
Each job is the prompt the model would get and the schema of its reply; the game
checks the agent's reply exactly as it checks the model's. The agent sees the
plot, as the game master must, so this is a different server from the players'
seat, and AI companions' jobs never come here.

It runs inside the web app (MCP over HTTP at /gm/mcp), because the jobs wait in
the engine's memory. Text only: no job carries a picture or a photo.
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from generated_adventures.mcp_refusals import refusals
from generated_adventures.webapp.services import game_flow

gm = MCPServer(
    name="adventures-gm",
    title="Generated Adventures: the game master's chair",
    instructions=(
        "You are the game master of a tabletop adventure that people play in a "
        "browser. Call next_job, and keep calling it while the game goes on; "
        "a job you leave untouched for five minutes goes to the next agent. "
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
async def next_job(game_id: str | None = None, wait_seconds: int = 30) -> str:
    """Take the next job of any game an agent runs, or of game_id only, waiting
    up to wait_seconds (30 at most) for one."""
    job = await game_flow.gm_chair().next_job(game_id, wait=wait_seconds)
    if job is None:
        return "No job yet: the players are thinking. Call next_job again."
    return job.brief()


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
