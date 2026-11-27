"""Claude's heroes: the game summons Claude when a hero it plays has something to
do, and the run plays it from the hero's seat with the seat's tools. Claude
Code is faked here: each fake run does what a test gives it, through mcp_seat.
The `table` fixture is the eval game after scene 6 (Mira Quill and Bran Holt)."""

import asyncio
import re
from types import SimpleNamespace
from typing import cast

import pytest
from mcp.server.mcpserver import Context

from generated_adventures.core import claude_code
from generated_adventures.core.generation import characters, scenes
from generated_adventures.core.models import GeneratedArchetype, PromptType
from generated_adventures.webapp import mcp_seat
from generated_adventures.webapp.services import game_flow

ROLE = claude_code.Role("adventures-seat", "http://127.0.0.1:8000/seat/mcp", "sonnet")


@pytest.fixture(autouse=True)
async def fresh(monkeypatch):
    """Nothing left over from another test; runs still going are stopped."""
    for name in (
        "_seats",
        "_turns",
        "_moves",
        "_waiting",
        "_castings",
        "_claude_tokens",
        "_claude_runs",
        "_claude_failed",
        "_claude_conversations",
        "_pages",
        "_closing",
    ):
        monkeypatch.setattr(game_flow, name, {})
    for name in ("_gone", "_closed"):
        monkeypatch.setattr(game_flow, name, set())
    monkeypatch.setattr(game_flow, "claude_role", ROLE)
    monkeypatch.setattr(game_flow, "CLOSE_AFTER", 0.05)
    yield
    for task in [*game_flow._claude_runs.values(), *game_flow._moves.values()]:
        task.cancel()


@pytest.fixture
def claude(monkeypatch):
    """Fake Claude Code: call it with what a run does, act(prompt, ctx, hero);
    returns the runs: (hero or None, conversation, resumed)."""
    runs: list[tuple[str | None, str, bool]] = []

    def install(act):
        async def run(role, prompt, conversation, resume, headers=None):
            assert role is ROLE and headers is not None
            found = re.search(r"You play (.+?) at", prompt)
            hero = found.group(1) if found else None
            runs.append((hero, conversation, resume))
            ctx = cast(Context, SimpleNamespace(headers=headers))
            await act(prompt, ctx, hero)
            return "Done."

        monkeypatch.setattr(claude_code, "run", run)
        return runs

    return install


@pytest.fixture
def claude_party(table):
    """Both heroes are Claude's."""
    table.players, table.claude_heroes = 0, 2
    for c in table.characters:
        c.played_by = "claude"
    return table


@pytest.fixture
def next_scene(monkeypatch):
    """Scene generation stubbed: records the action the game master was given."""
    played: list[str] = []

    async def writes_a_scene(**kwargs):
        played.append(kwargs["player_action"])
        scene = scenes._make_scene(
            7, "Joss sighs and talks.", PromptType(type="action", prompt_text="Now?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", writes_a_scene)
    return played


async def settled() -> None:
    """Until no run of Claude is going."""
    for _ in range(200):
        if all(t.done() for t in game_flow._claude_runs.values()):
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Claude's runs didn't stop")


async def test_the_scene_summons_claude_for_each_of_its_heroes(
    claude_party, claude, next_scene, no_rendering
):
    async def moves(prompt, ctx, hero):
        seen = await mcp_seat.look(claude_party.id, ctx=ctx)
        assert f"You play {hero}." in seen and "your move" in seen
        await mcp_seat.take_turn(
            claude_party.id, 6, ctx=ctx, moves={hero: f"{hero} steps forward."}
        )

    runs = claude(moves)
    game_flow.open_turn(claude_party.id)
    await settled()
    assert await game_flow.next_scene(claude_party.id, after=6, wait=2) is not None

    assert sorted(hero for hero, _, _ in runs) == ["Bran Holt", "Mira Quill"]
    assert "Mira Quill: Mira Quill steps forward." in next_scene[0]
    # Each hero keeps its own conversation, saved with the game.
    saved = {c.name: c.conversation for c in claude_party.characters}
    assert {hero: conv for hero, conv, _ in runs} == saved
    assert not any(resumed for _, _, resumed in runs)


async def test_a_hero_resumes_its_conversation_and_answers_what_it_is_asked(
    claude_party, claude
):
    claude_party.characters[1].conversation = "bran-1"

    async def answers(prompt, ctx, hero):
        assert "waits for your answer" in prompt
        seen = await mcp_seat.look(claude_party.id, ctx=ctx)
        found = re.search(r"^- \[(\d+)\]", seen, re.M)
        assert found, seen
        question = int(found.group(1))
        await mcp_seat.answer(claude_party.id, question, "Ready.", ctx=ctx)

    runs = claude(answers)
    moved = {"Bran Holt": "I wait.", "Mira Quill": "I ask."}  # only words wait
    game_flow._turns[claude_party.id] = game_flow.Turn(6, moved)
    asked = await game_flow.say(claude_party.id, "Mira Quill", "Bran Holt", "Ready?")
    await settled()

    assert asked is None  # Bran answers when Claude has been summoned
    assert runs == [("Bran Holt", "bran-1", True)]
    talk = claude_party.scenes[-1].table_talk
    assert talk[-1].reply == "Ready."


async def test_claude_that_does_nothing_fails_and_can_be_asked_again(
    claude_party, claude
):
    async def does_nothing(prompt, ctx, hero):
        pass

    runs = claude(does_nothing)
    game_flow.open_turn(claude_party.id)
    await settled()

    assert len(runs) == 2 * game_flow.CLAUDE_TRIES
    assert game_flow.claude_failure(claude_party.id, "Mira") == "Done."
    game_flow.open_turn(claude_party.id)  # it isn't summoned again for the same
    await settled()
    assert len(runs) == 2 * game_flow.CLAUDE_TRIES

    game_flow.retry_claude(claude_party.id, "Mira")
    await settled()
    assert len(runs) == 3 * game_flow.CLAUDE_TRIES


async def test_a_conversation_claude_code_deleted_is_started_anew(
    claude_party, claude, monkeypatch
):
    mira = claude_party.characters[0]
    mira.conversation = "gone"
    claude_party.characters[1].played_by = "person"
    claude_party.players, claude_party.claude_heroes = 1, 1
    claude_party.characters.reverse()  # the person's hero comes first

    async def moves(prompt, ctx, hero):
        await mcp_seat.take_turn(claude_party.id, 6, ctx=ctx, moves={hero: "I look."})

    runs = claude(moves)
    real = claude_code.run

    async def gone_once(role, prompt, conversation, resume, headers=None):
        if conversation == "gone":
            runs.append((None, conversation, resume))
            raise claude_code.ConversationGone("No conversation found")
        return await real(role, prompt, conversation, resume, headers)

    monkeypatch.setattr(claude_code, "run", gone_once)
    game_flow.open_turn(claude_party.id)
    await settled()

    assert runs[0] == (None, "gone", True)
    assert runs[1][1] == mira.conversation != "gone" and not runs[1][2]
    assert game_flow.given_move(claude_party.id, "Mira Quill") == "I look."


async def test_a_game_nobody_has_open_closes_and_opens_again(
    claude_party, claude, gm_chair
):
    stopped = asyncio.Event()

    async def thinks(prompt, ctx, hero):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    runs = claude(thinks)
    game_id = claude_party.id
    assert game_flow.page_shows(game_id, "page-1")
    game_flow.open_turn(game_id)
    await asyncio.sleep(0.01)
    assert len(runs) == 2

    game_flow.page_left("page-1")
    await asyncio.sleep(0.1)  # gone longer than CLOSE_AFTER

    assert game_flow.table_closed(game_id) and gm_chair.closed == {game_id}
    await asyncio.wait_for(stopped.wait(), 1)  # its runs were stopped
    game_flow.open_turn(game_id)
    await asyncio.sleep(0.01)
    assert len(runs) == 2  # nothing is summoned for a closed game
    seen = await mcp_seat.look(game_id, ctx=cast(Context, SimpleNamespace(headers={})))
    assert seen == game_flow.TABLE_CLOSED

    game_flow.page_shows(game_id, "page-2")  # someone opens it again
    await asyncio.sleep(0.01)
    assert not game_flow.table_closed(game_id) and not gm_chair.closed
    assert len(runs) == 4  # both heroes are summoned again


async def test_a_page_that_comes_back_in_time_keeps_its_game_open(claude_party):
    game_id = claude_party.id
    game_flow.page_shows(game_id, "page-1")
    game_flow.page_left("page-1")  # a reload, or the network blinking
    game_flow.page_back("page-1")
    await asyncio.sleep(0.1)
    assert not game_flow.table_closed(game_id)

    game_flow.page_shows("another game", "page-1")  # the page moves on
    await asyncio.sleep(0.1)
    assert game_flow.table_closed(game_id)


async def test_claude_chooses_the_hero_of_its_own_seat(
    table, claude, monkeypatch, make_character
):
    table.scenes, table.characters = [], []
    table.players, table.claude_heroes = 0, 1
    names = ["The Lamplighter", "The Clerk"]

    async def archetypes(**kwargs):
        return [
            GeneratedArchetype(name=n, role="R", hook="H.", concept="C.") for n in names
        ]

    async def write(**kwargs):
        return make_character(kwargs["custom_name"], archetype=kwargs["archetype"].name)

    monkeypatch.setattr(characters, "generate_archetypes", archetypes)
    monkeypatch.setattr(characters, "generate_hero", write)

    async def chooses(prompt, ctx, hero):
        assert hero is None and "choose_hero" in prompt
        assert "## Choose a hero" in await mcp_seat.look(table.id, ctx=ctx)
        await mcp_seat.choose_hero(
            table.id, "The Clerk", "female", "adult", ctx=ctx, name="Ada Quire"
        )

    runs = claude(chooses)
    await game_flow.offer_archetypes(table.id)
    game_flow.open_choosing(table.id)
    await settled()
    casting = game_flow._castings.get(table.id)
    if casting is not None:
        await asyncio.wait(list(casting.making.values()), timeout=1)

    [ada] = table.characters
    assert (ada.name, ada.archetype, ada.played_by) == (
        "Ada Quire",
        "The Clerk",
        "claude",
    )
    assert ada.conversation == runs[0][1]  # it remembers choosing
    token = next(iter(game_flow._claude_tokens))
    assert game_flow.seated_heroes(table.id, token) == ["Ada Quire"]
