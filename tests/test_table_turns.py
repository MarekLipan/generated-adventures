"""The turn: every hero's move, from wherever the hero is played, then one scene.

People's moves come from the browser, agents' from their seats (tests/
test_mcp_seat.py), AI companions' from the game's AI player. The `table` and
`scripted` fixtures are in tests/conftest.py: Mira Quill is a person's hero,
Bran Holt an AI companion.
"""

import asyncio

import pytest

from generated_adventures.core.generation import scenes
from generated_adventures.core.models import PromptType
from generated_adventures.webapp.services import game_flow


@pytest.fixture(autouse=True)
async def fresh_turns(monkeypatch):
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
def writes(monkeypatch):
    """Scene generation stubbed: records each action; fails while ``failing``."""
    actions: list[str] = []
    failing = [False]

    async def writes_a_scene(**kwargs):
        actions.append(kwargs["player_action"])
        if failing[0]:
            raise RuntimeError("the game master is busy")
        scene = scenes._make_scene(
            7, "The tide turns.", PromptType(type="action", prompt_text="Now?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", writes_a_scene)
    return actions, failing


async def test_a_persons_move_and_an_ai_companions_make_one_turn(
    table, scripted, writes
):
    scripted([])
    actions, _ = writes

    game_flow.give_moves(table.id, 6, {"Mira Quill": "I distract Joss."})
    assert await game_flow.next_scene(table.id, after=6, wait=0.5) is None
    assert game_flow.turn_ready(table.id) and not actions  # a person goes on

    game_flow.play_turn(table.id, 6)
    game_flow.play_turn(table.id, 6)  # a second page's click plays nothing more
    assert await game_flow.next_scene(table.id, after=6, wait=2) is not None

    assert actions == [
        "Mira Quill: I distract Joss., Bran Holt: I climb in. (0 answers heard)"
    ]
    current = game_flow.get_current_scene(table.id)
    assert current is not None and current.id == 7


async def test_a_party_with_no_people_or_agents_makes_its_own_choice(
    table, scripted, writes
):
    scripted([])
    actions, _ = writes
    table.characters[0].played_by = "ai"
    options = ["Wait for the night ferry", "Search Maren's hut"]
    table.scenes[-1].prompt = PromptType(
        type="party_choice", prompt_text="What now?", options=options
    )

    game_flow.open_turn(table.id)
    assert await game_flow.next_scene(table.id, after=6, wait=2) is not None

    assert len(actions) == 1 and actions[0] in options


async def test_people_cannot_go_on_before_every_move_is_in(table, writes):
    actions, _ = writes
    table.characters[1].played_by = "agent"
    game_flow.give_moves(table.id, 6, {"Mira Quill": "I wait."})

    game_flow.play_turn(table.id, 6)

    assert not game_flow.turn_ready(table.id) and not actions


async def test_a_turn_of_only_peoples_moves_plays_at_once(table, scripted, writes):
    scripted([])
    actions, _ = writes
    table.scenes[-1].prompt = PromptType(
        type="action", prompt_text="Mira?", target_character="Mira Quill"
    )
    game_flow.give_moves(table.id, 6, {"Mira Quill": "I wait."})
    assert await game_flow.next_scene(table.id, after=6, wait=2) is not None
    assert len(actions) == 1


async def test_an_agents_party_choice_waits_for_the_people(table, scripted, writes):
    scripted([])
    actions, _ = writes
    table.characters[1].played_by = "agent"
    table.scenes[-1].prompt = PromptType(
        type="party_choice", prompt_text="What now?", options=["Wait", "Search"]
    )
    game_flow.give_moves(table.id, 6, {"Bran Holt": "Search"})
    assert game_flow.turn_ready(table.id) and not actions

    game_flow.give_moves(table.id, 6, {"Mira Quill": "Wait"})  # a person overrules
    game_flow.play_turn(table.id, 6)
    assert await game_flow.next_scene(table.id, after=6, wait=2) is not None
    assert actions == ["Wait"]


async def test_a_failed_scene_keeps_the_moves_for_a_retry(table, scripted, writes):
    scripted([])
    actions, failing = writes
    failing[0] = True
    table.characters[1].played_by = "person"

    game_flow.give_moves(table.id, 6, {"Mira": "I wait.", "Bran Holt": "I watch."})
    assert await game_flow.next_scene(table.id, after=6, wait=2) is None
    assert "busy" in str(game_flow.turn_error(table.id))

    failing[0] = False
    game_flow.retry_turn(table.id)
    assert await game_flow.next_scene(table.id, after=6, wait=2) is not None
    assert actions == ["Mira Quill: I wait., Bran Holt: I watch."] * 2


async def test_a_move_for_an_old_scene_or_another_hero_is_refused(table, scripted):
    scripted([])
    with pytest.raises(game_flow.TurnTaken, match="story is at scene 6"):
        game_flow.give_moves(table.id, 5, {"Mira": "Hello."})
    table.scenes[-1].prompt = PromptType(
        type="action", prompt_text="Mira?", target_character="Mira Quill"
    )
    with pytest.raises(ValueError, match="for Mira Quill, not Bran"):
        game_flow.give_moves(table.id, 6, {"Bran": "Me too."})
