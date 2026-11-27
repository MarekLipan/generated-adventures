"""Choosing the heroes: the host chooses, or leaves a seat to its player (the
game's AI player or an agent at its seat), who chooses from what is left. The
`table` fixture is the eval game; here its party is still to be made."""

import asyncio
import json
from types import SimpleNamespace
from typing import cast

import pytest
from eval_fixture import build_fixture
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core.generation import characters
from generated_adventures.core.models import GeneratedArchetype
from generated_adventures.webapp import mcp_seat
from generated_adventures.webapp.services import game_flow

AGENT = cast(Context, SimpleNamespace(headers={"mcp-session-id": "agent-1"}))
NAMES = ["The Lamplighter", "The Smuggler", "The Tidecaller", "The Clerk"]


@pytest.fixture
async def setup(table, monkeypatch, make_character):
    """A table with no people: one AI companion and two agents' heroes, its
    archetypes written and its heroes not yet chosen. Writing a hero is stubbed."""
    for name in ("_castings", "_seats"):
        monkeypatch.setattr(game_flow, name, {})
    table.scenes, table.characters = [], []
    table.players, table.ai_companions, table.agent_heroes = 0, 1, 2

    async def archetypes(**kwargs):
        return [
            GeneratedArchetype(name=n, role="Role", hook="Hook.", concept="Look.")
            for n in NAMES
        ]

    async def write(**kwargs):
        name = kwargs["custom_name"] or f"Hero {kwargs['player_index']}"
        return make_character(
            name,
            archetype=kwargs["archetype"].name,
            gender=kwargs["gender"],
            age=kwargs["age"],
        )

    monkeypatch.setattr(characters, "generate_archetypes", archetypes)
    monkeypatch.setattr(characters, "generate_hero", write)
    yield table
    tasks = [t for c in game_flow._castings.values() for t in c.making.values()]
    if tasks:
        await asyncio.wait(tasks, timeout=1)


@pytest.fixture
def ai_chooses(fake_llm):
    """The AI player chooses The Smuggler; returns the prompts it was given."""
    choice = {"archetype": "the smuggler", "gender": "female", "age": "older"}
    return fake_llm(lambda: ModelResponse(parts=[TextPart(json.dumps(choice))]))


async def made(game_id: str) -> None:
    for _ in range(50):
        if not game_flow.choosing_heroes(game_id):
            return
        await asyncio.sleep(0.02)
    raise AssertionError(game_flow.seats_left_to_players(game_id))


async def test_without_people_every_seat_chooses_its_own_hero(setup, ai_chooses):
    await game_flow.offer_archetypes(setup.id)
    assert game_flow.next_seat_to_choose(setup.id) is None  # no host's seat
    game_flow.open_choosing(setup.id)

    assert "## Choose a hero" in await mcp_seat.look(setup.id, ctx=AGENT)
    said = await mcp_seat.choose_hero(
        setup.id, "Tidecaller", "male", "young", ctx=AGENT, name="Corin Vale"
    )
    assert "You chose The Tidecaller" in said
    await mcp_seat.choose_hero(setup.id, "The Clerk", "nonbinary", "adult", ctx=AGENT)
    await made(setup.id)

    party = [(c.name, c.archetype, c.played_by) for c in setup.characters]
    assert party == [  # in seat order, whoever finished first
        ("Hero 1", "The Smuggler", "ai"),
        ("Corin Vale", "The Tidecaller", "agent"),
        ("Hero 3", "The Clerk", "agent"),
    ]
    assert setup.characters[0].gender == "female"
    assert game_flow.seated_heroes(setup.id, "agent-1") == ["Corin Vale", "Hero 3"]
    seen = await mcp_seat.look(setup.id, ctx=AGENT)
    assert "# The party is ready" in seen and "You play Corin Vale, Hero 3." in seen


async def test_the_ai_player_chooses_from_what_is_left_without_the_plot(
    setup, ai_chooses
):
    scenario, _ = build_fixture()
    setup.players, setup.agent_heroes = 1, 0  # a person, then the AI companion
    await game_flow.offer_archetypes(setup.id)
    assert game_flow.next_seat_to_choose(setup.id) == 1
    smuggler = game_flow.archetypes_left(setup.id)[1]
    hero = await game_flow.write_hero(setup.id, 1, smuggler, "male", "adult")
    game_flow.cast_hero(setup.id, 1, hero)

    assert game_flow.next_seat_to_choose(setup.id) == 2
    game_flow.let_choose(setup.id, 2)
    game_flow.open_choosing(setup.id)
    await made(setup.id)

    prompt = ai_chooses[0]
    assert "The Smuggler" not in prompt.split("THE SETTING")[0]  # taken
    assert game_flow.public_setting(setup.id) in prompt
    plot = scenario.dm_notes.split("\n## ", 2)[2]
    assert not any(line in prompt for line in plot.splitlines() if len(line) > 30)
    # It asked for The Smuggler, which the person took: it gets the first one left.
    assert setup.characters[1].archetype == "The Lamplighter"


async def test_an_agent_chooses_only_once_the_host_is_done(setup):
    setup.players, setup.ai_companions = 1, 0
    await game_flow.offer_archetypes(setup.id)
    game_flow.let_choose(setup.id, 2)

    with pytest.raises(ToolError, match="host is still choosing"):
        await mcp_seat.choose_hero(setup.id, "The Clerk", "male", "adult", ctx=AGENT)
    game_flow.open_choosing(setup.id)
    with pytest.raises(ToolError, match="choose one of: The Lamplighter"):
        await mcp_seat.choose_hero(setup.id, "The Bard", "male", "adult", ctx=AGENT)
    with pytest.raises(ToolError, match="gender is one of"):
        await mcp_seat.choose_hero(setup.id, "The Clerk", "elf", "adult", ctx=AGENT)
    await mcp_seat.choose_hero(setup.id, "The Clerk", "male", "adult", ctx=AGENT)
    with pytest.raises(ToolError, match="No agent's hero is left"):
        await mcp_seat.choose_hero(setup.id, "The Smuggler", "male", "adult", ctx=AGENT)


async def test_the_host_chooses_for_a_seat_no_agent_came_to(setup):
    setup.ai_companions = 0
    await game_flow.offer_archetypes(setup.id)
    game_flow.open_choosing(setup.id)
    assert [s.state for s in game_flow.seats_left_to_players(setup.id)] == [
        "waiting",
        "waiting",
    ]

    game_flow.choose_for(setup.id, 2)

    assert game_flow.next_seat_to_choose(setup.id) == 2
    assert [s.seat for s in game_flow.seats_left_to_players(setup.id)] == [1]


async def test_a_hero_that_failed_can_be_tried_again(setup, fake_llm):
    def busy():
        raise RuntimeError("the text model is down")

    fake_llm(busy)
    setup.agent_heroes = 0
    await game_flow.offer_archetypes(setup.id)
    game_flow.open_choosing(setup.id)
    await asyncio.sleep(0.05)
    [status] = game_flow.seats_left_to_players(setup.id)
    assert status.state == "failed"

    game_flow.retry_hero(setup.id, 1)
    assert game_flow.seats_left_to_players(setup.id)[0].state == "writing"


async def test_choosing_cut_off_by_a_restart_goes_on_for_the_missing_seats(
    setup, make_character, ai_chooses
):
    # The app stopped with the second agent's hero saved, before the AI
    # companion's (seat 1) and the first agent's (seat 2) were written.
    clerk = make_character("Mira", archetype="The Clerk", played_by="agent")
    setup.characters = [clerk]
    assert game_flow.heroes_left_unchosen(setup.id)

    await game_flow.offer_archetypes(setup.id)
    assert not game_flow.heroes_left_unchosen(setup.id)
    assert game_flow.next_seat_to_choose(setup.id) is None
    assert [s.seat for s in game_flow.seats_left_to_players(setup.id)] == [1, 3]
    assert "The Clerk" not in [a.name for a in game_flow.archetypes_left(setup.id)]

    game_flow.open_choosing(setup.id)
    await mcp_seat.choose_hero(setup.id, "Lamplighter", "male", "adult", ctx=AGENT)
    await made(setup.id)

    party = [(c.name, c.archetype, c.played_by) for c in setup.characters]
    assert party == [  # in seat order, and nobody chosen twice
        ("Hero 1", "The Smuggler", "ai"),
        ("Mira", "The Clerk", "agent"),
        ("Hero 3", "The Lamplighter", "agent"),
    ]


async def test_a_person_chooses_again_for_the_seats_a_restart_cut_off(
    setup, make_character
):
    setup.players = 1  # a person, an AI companion, two agents
    setup.characters = [make_character("Ash", played_by="person")]
    await game_flow.offer_archetypes(setup.id)

    assert game_flow.next_seat_to_choose(setup.id) == 2


def test_a_party_that_was_finished_is_not_chosen_again(setup, make_character):
    setup.ai_companions, setup.agent_heroes = 1, 0
    assert not game_flow.heroes_left_unchosen(setup.id)  # no hero saved yet
    setup.characters = [make_character("Ash", played_by="ai")]
    assert not game_flow.heroes_left_unchosen(setup.id)


async def test_list_tables_shows_heroes_for_agents_to_choose(setup, monkeypatch):
    monkeypatch.setattr(
        game_flow, "list_saved_games", lambda: [(setup.id, "The Tolls", "")]
    )
    setup.ai_companions = 0
    await game_flow.offer_archetypes(setup.id)

    assert "choosing heroes;" in await mcp_seat.list_tables()
    game_flow.open_choosing(setup.id)
    assert "2 agent's hero(es) for you to choose" in await mcp_seat.list_tables()
