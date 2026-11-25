"""A seat at the table: an MCP client plays a person's hero, and sees no more than
a player would. The `table` and `scripted` fixtures are in tests/conftest.py."""

import asyncio

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from generated_adventures.core.generation import scenes
from generated_adventures.core.models import PromptType
from generated_adventures.webapp import mcp_seat
from generated_adventures.webapp.services import game_flow


@pytest.fixture(autouse=True)
async def finish_moves():
    """Let the AI moves a test started finish before its event loop closes."""
    yield
    pending = [t for t in game_flow._moves.values() if not t.done()]
    await asyncio.gather(*pending, return_exceptions=True)


@pytest.fixture
def next_scene(monkeypatch):
    """Scene generation stubbed: returns the action the game master was given."""
    played = []

    async def writes_a_scene(**kwargs):
        played.append(kwargs["player_action"])
        scene = scenes._make_scene(
            7, "Joss sighs and talks.", PromptType(type="action", prompt_text="Now?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", writes_a_scene)
    return played


async def test_the_seat_sees_what_a_player_sees_and_nothing_more(table, scripted):
    scripted([])

    seen = await mcp_seat.look(table.id)

    assert table.scenes[-1].text in seen and "Signal Lantern" in seen  # story map
    assert "Mira Quill: your move" in seen and "Bran Holt (AI companion)" in seen
    for node in table.world_graph.nodes.values():
        if node.hidden_note:
            assert node.hidden_note not in seen
        if node.type == "secret" and not node.discovered_at(6):
            assert node.name not in seen, node.name
    assert "WORLD STATE" not in seen


async def test_a_turn_from_the_seat_includes_the_companions_move(
    table, scripted, next_scene
):
    scripted([])

    after = await mcp_seat.take_turn(
        table.id, 6, moves={"Mira": "I ask Joss who lit the lantern."}
    )

    assert next_scene == [
        "Mira Quill: I ask Joss who lit the lantern., "
        "Bran Holt: I climb in. (0 answers heard)"
    ]
    assert after.startswith("# Scene 7")


async def test_a_dice_check_is_rolled_by_the_game(table, scripted, next_scene):
    scripted([])
    table.scenes[-1].prompt = PromptType(
        type="dice_check",
        dice_type="d6",
        target_character="Mira Quill",
        prompt_text="Mira, roll to read Joss's face.",
    )

    await mcp_seat.take_turn(table.id, 6, moves={"Mira Quill": "20"})

    assert next_scene[0] in {str(n) for n in range(1, 7)}  # the claimed 20 is ignored


async def test_a_party_choice_must_be_one_of_the_options(table, scripted, next_scene):
    scripted([])
    options = ["Wait for the night ferry", "Search Maren's hut"]
    table.scenes[-1].prompt = PromptType(
        type="party_choice", prompt_text="What now?", options=options
    )

    with pytest.raises(ToolError, match="Choose one of"):
        await mcp_seat.take_turn(table.id, 6, choice="Burn the docks")
    await mcp_seat.take_turn(table.id, 6, choice="search maren's hut")

    assert next_scene == ["Search Maren's hut"]


async def test_a_turn_already_played_is_refused(table, scripted, next_scene):
    scripted([])
    with pytest.raises(ToolError, match="story is at scene 6, not 5"):
        await mcp_seat.take_turn(table.id, 5, moves={"Mira": "Hello."})


async def test_the_seat_never_speaks_for_an_ai_companion(table, scripted):
    scripted([])
    with pytest.raises(ToolError, match="AI companion and acts for itself"):
        await mcp_seat.ask_game_master(table.id, "Bran Holt", "Is Quell guilty?")


async def test_a_companion_waits_for_the_seats_answer(table, scripted, next_scene):
    scripted([("talk_to", {"hero_name": "Mira", "message": "Keep Joss talking?"})])

    first = await mcp_seat.take_turn(table.id, 6, moves={"Mira": "I smile at Joss."})

    assert "[0] Bran Holt asks Mira Quill: Keep Joss talking?" in first
    assert next_scene == []  # no turn until Bran has his answer
    await mcp_seat.answer_companion(table.id, 0, "Yes, go on.")
    await asyncio.sleep(0.05)
    await mcp_seat.take_turn(table.id, 6, moves={"Mira": "I smile at Joss."})

    assert table.scenes[-2].table_talk[0].reply == "Yes, go on."
    assert next_scene == [
        "Mira Quill: I smile at Joss., Bran Holt: I climb in. (1 answers heard)"
    ]


async def test_every_seat_tool_is_listed():
    tools = {t.name: t for t in await mcp_seat.seat.list_tools()}
    assert set(tools) == {
        "list_tables",
        "look",
        "ask_game_master",
        "talk_to_companion",
        "answer_companion",
        "take_turn",
    }
    assert tools["look"].annotations and tools["look"].annotations.read_only_hint


async def test_a_refusal_reaches_the_client_in_full(table, scripted):
    """mcp hides an unexpected error's message; a refusal must say what to fix."""
    scripted([])
    with pytest.raises(ToolError, match="AI companion and acts for itself"):
        await mcp_seat.seat.call_tool(
            "ask_game_master",
            {"game_id": table.id, "hero": "Bran Holt", "question": "Who did it?"},
        )
