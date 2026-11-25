"""Seats at the table: agents play heroes over MCP, each from its own seat, and see
no more than a player would. The `table` and `scripted` fixtures are in
tests/conftest.py: Mira Quill is an agent's hero here, Bran Holt an AI companion."""

import asyncio
from types import SimpleNamespace
from typing import cast

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from generated_adventures.core.generation import scenes
from generated_adventures.core.models import PromptType
from generated_adventures.webapp import mcp_seat
from generated_adventures.webapp.services import game_flow

# Two agents, told apart by their MCP sessions.
ME = cast(Context, SimpleNamespace(headers={"mcp-session-id": "agent-1"}))
OTHER = cast(Context, SimpleNamespace(headers={"mcp-session-id": "agent-2"}))


@pytest.fixture(autouse=True)
async def fresh_table(monkeypatch):
    """No seats, turns or moves left over from another test; the AI moves a test
    started finish (or, still waiting for an answer, stop) before its loop ends."""
    for name in ("_seats", "_turns", "_moves", "_waiting"):
        monkeypatch.setattr(game_flow, name, {})
    yield
    tasks = [
        *game_flow._moves.values(),
        *(t.playing for t in game_flow._turns.values()),
    ]
    pending = [t for t in tasks if t is not None and not t.done()]
    if pending:
        _done, stuck = await asyncio.wait(pending, timeout=1)
        for task in stuck:
            task.cancel()


@pytest.fixture
def seated(table):
    """Mira Quill is an agent's hero, and agent-1 sits in her seat."""
    table.characters[0].played_by = "agent"
    game_flow.take_seat(table.id, "Mira", "agent-1")
    return table


@pytest.fixture
def next_scene(monkeypatch):
    """Scene generation stubbed: records the action the game master was given."""
    played = []

    async def writes_a_scene(**kwargs):
        played.append(kwargs["player_action"])
        scene = scenes._make_scene(
            7, "Joss sighs and talks.", PromptType(type="action", prompt_text="Now?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", writes_a_scene)
    return played


async def played(table) -> None:
    """Wait for the turn to be played."""
    assert await game_flow.next_scene(table.id, after=6, wait=2) is not None


async def test_a_seat_sees_what_a_player_sees_and_nothing_more(seated, scripted):
    scripted([])

    seen = await mcp_seat.look(seated.id, ctx=ME)

    assert seated.scenes[-1].text in seen and "Signal Lantern" in seen  # story map
    assert "You play Mira Quill." in seen
    assert "Mira Quill (you): your move" in seen and "Bran Holt (AI companion)" in seen
    for node in seated.world_graph.nodes.values():
        if node.hidden_note:
            assert node.hidden_note not in seen
        if node.type == "secret" and not node.discovered_at(6):
            assert node.name not in seen, node.name
    assert "WORLD STATE" not in seen


async def test_an_agent_sits_only_in_a_free_agents_seat(table, scripted):
    scripted([])
    table.characters[0].played_by = "agent"

    with pytest.raises(ToolError, match="Bran Holt is played by the game's AI"):
        await mcp_seat.sit_down(table.id, "Bran", ctx=ME)
    assert "You play Mira Quill" in await mcp_seat.sit_down(table.id, "Mira", ctx=ME)
    with pytest.raises(ToolError, match="Another agent sits in Mira Quill's seat"):
        await mcp_seat.sit_down(table.id, "Mira", ctx=OTHER)

    await mcp_seat.stand_up(table.id, "Mira Quill", ctx=ME)
    assert "You play Mira Quill" in await mcp_seat.sit_down(table.id, "Mira", ctx=OTHER)


async def test_the_turn_waits_for_every_hero_then_plays_once(
    seated, scripted, next_scene
):
    scripted([])

    status = await mcp_seat.take_turn(
        seated.id, 6, moves={"Mira": "I ask Joss who lit the lantern."}, ctx=ME
    )
    await played(seated)

    assert "Your move is in" in status
    assert next_scene == [
        "Mira Quill: I ask Joss who lit the lantern., "
        "Bran Holt: I climb in. (0 answers heard)"
    ]


async def test_a_dice_check_is_rolled_by_the_game(seated, scripted, next_scene):
    scripted([])
    seated.scenes[-1].prompt = PromptType(
        type="dice_check",
        dice_type="d6",
        target_character="Mira Quill",
        prompt_text="Mira, roll to read Joss's face.",
    )

    await mcp_seat.take_turn(seated.id, 6, moves={"Mira Quill": "20"}, ctx=ME)
    await played(seated)

    assert next_scene[0] in {str(n) for n in range(1, 7)}  # the claimed 20 is ignored


async def test_a_party_choice_must_be_one_of_the_options(seated, scripted, next_scene):
    scripted([])
    options = ["Wait for the night ferry", "Search Maren's hut"]
    seated.scenes[-1].prompt = PromptType(
        type="party_choice", prompt_text="What now?", options=options
    )

    with pytest.raises(ToolError, match="Choose one of"):
        await mcp_seat.take_turn(seated.id, 6, choice="Burn the docks", ctx=ME)
    await mcp_seat.take_turn(seated.id, 6, choice="search maren's hut", ctx=ME)
    await played(seated)

    assert next_scene == ["Search Maren's hut"]


async def test_a_turn_already_played_is_refused(seated, scripted, next_scene):
    scripted([])
    with pytest.raises(ToolError, match="story is at scene 6, not 5"):
        await mcp_seat.take_turn(seated.id, 5, moves={"Mira": "Hello."}, ctx=ME)


async def test_a_seat_speaks_only_for_its_own_hero(seated, scripted):
    scripted([])
    with pytest.raises(ToolError, match="You don't sit in Bran Holt's seat"):
        await mcp_seat.ask_game_master(seated.id, "Bran Holt", "Who did it?", ctx=ME)
    with pytest.raises(ToolError, match="You don't sit in Mira's seat"):
        await mcp_seat.ask_game_master(seated.id, "Mira", "Who did it?", ctx=OTHER)


async def test_agents_talk_without_waiting_on_each_other(seated, scripted):
    scripted([])
    seated.characters[1].played_by = "agent"  # Bran is an agent's hero too
    game_flow.take_seat(seated.id, "Bran", "agent-2")

    said = await mcp_seat.talk_to(
        seated.id, "Mira", "Bran Holt", "Keep Joss talking?", ctx=ME
    )
    assert said.startswith("Said.")  # Mira's agent isn't kept waiting

    seen = await mcp_seat.look(seated.id, ctx=OTHER)
    assert "[0] Mira Quill says to Bran Holt: Keep Joss talking?" in seen
    assert "[0]" not in await mcp_seat.look(seated.id, ctx=ME)  # not Mira's to answer
    await mcp_seat.answer(seated.id, 0, "Yes, go on.", ctx=OTHER)
    await asyncio.sleep(0.05)

    assert seated.scenes[-1].table_talk[0].reply == "Yes, go on."


async def test_an_ai_companion_waits_for_the_agents_answer(
    seated, scripted, next_scene
):
    scripted([("talk_to", {"hero_name": "Mira", "message": "Keep Joss talking?"})])

    seen = await mcp_seat.look(seated.id, wait_seconds=2, ctx=ME)  # Bran starts

    assert "[0] Bran Holt says to Mira Quill: Keep Joss talking?" in seen
    await mcp_seat.answer(seated.id, 0, "Yes, go on.", ctx=ME)
    await mcp_seat.take_turn(seated.id, 6, moves={"Mira": "I smile at Joss."}, ctx=ME)
    await played(seated)

    assert next_scene == [
        "Mira Quill: I smile at Joss., Bran Holt: I climb in. (1 answers heard)"
    ]


async def test_every_seat_tool_is_listed():
    tools = {t.name: t for t in await mcp_seat.seat.list_tools()}
    assert set(tools) == {
        "list_tables",
        "sit_down",
        "stand_up",
        "choose_hero",
        "look",
        "ask_game_master",
        "talk_to",
        "answer",
        "take_turn",
    }
    assert tools["look"].annotations and tools["look"].annotations.read_only_hint
    assert "ctx" not in tools["take_turn"].input_schema["properties"]


async def test_a_refusal_reaches_the_client_in_full(table, scripted):
    """mcp hides an unexpected error's message; a refusal must say what to fix."""
    scripted([])
    with pytest.raises(ToolError, match="played by the game's AI player"):
        await mcp_seat.seat.call_tool(
            "sit_down", {"game_id": table.id, "hero": "Bran Holt"}
        )
