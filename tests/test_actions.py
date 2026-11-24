"""The action check: what a player's action takes for granted, checked against the graph.

Runs on the evaluation save (scripts/eval_fixture.py), the Brinewater mystery after
scene 6: the party is at the Old Lighthouse, Isolde is dead, Voss is hostile, the
Saltmarsh Bridge burned and the Drowned Ledger lies at the Smugglers' Cove.
"""

import pytest
from eval_fixture import build_fixture
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import game, persistence
from generated_adventures.core.generation import scenes
from generated_adventures.core.generation.actions import read_action
from generated_adventures.core.knowledge.actions import (
    ActionClaim,
    ActionReading,
    action_catalog,
    check_action,
)
from generated_adventures.core.llm import GenerationError
from generated_adventures.core.models import GeneratedScene, PromptType

LEADER = "Harbourmaster Quell leads the Gull Syndicate"
INFORMANT = "Old Maren is the Syndicate's informant"


@pytest.fixture
def graph():
    return build_fixture()[1].world_graph


def _kinds(graph, *claims: ActionClaim, carried=()) -> list[str]:
    notes = check_action(graph, 6, ActionReading(claims=list(claims)), list(carried))
    return [n.kind for n in notes]


def _claim(kind, name=None) -> ActionClaim:
    return ActionClaim(kind=kind, name=name, quote="...")


def test_an_item_the_party_lacks_gets_a_note(graph):
    notes = check_action(
        graph, 6, ActionReading(claims=[_claim("item", "the drowned ledger")]), []
    )
    assert [n.kind for n in notes] == ["item"]
    assert "Drowned Ledger" in notes[0].text
    assert "Smugglers' Cove" not in notes[0].text  # no free directions


def test_an_item_carried_or_at_hand_is_fine(graph):
    assert (
        _kinds(graph, _claim("item", "Drowned Ledger"), carried=["drowned ledger"])
        == []
    )
    # The lantern hangs in the lighthouse, where the party is.
    assert _kinds(graph, _claim("item", "Signal Lantern")) == []


def test_the_dead_and_the_hostile_get_notes(graph):
    notes = check_action(
        graph,
        6,
        ActionReading(
            claims=[
                _claim("character", "Isolde Fenn"),
                _claim("character", "Captain Voss"),
                _claim("character", "Joss the Lamplighter"),
            ]
        ),
        [],
    )
    assert [n.kind for n in notes] == ["dead", "hostile"]
    assert "dead since scene 5" in notes[0].text
    assert "hostile toward the party since scene 3" in notes[1].text


def test_a_burned_place_and_one_out_of_reach_get_notes(graph):
    notes = check_action(
        graph,
        6,
        ActionReading(
            claims=[
                _claim("place", "Saltmarsh Bridge"),
                _claim("place", "Smugglers' Cove"),
                _claim("place", "Customs House"),
            ]
        ),
        [],
    )
    assert [n.kind for n in notes] == ["place", "place"]
    assert "burned since scene 4" in notes[0].text
    assert "no open route leads there from Old Lighthouse" in notes[1].text


def test_only_a_locked_secret_gets_a_note(graph):
    assert _kinds(graph, _claim("secret", LEADER)) == ["secret"]
    assert _kinds(graph, _claim("secret", INFORMANT)) == []  # may come out now


def test_an_early_ending_gets_a_note(graph):
    assert _kinds(graph, _claim("ending")) == ["ending"]


def test_unknown_names_and_repeats_are_dropped(graph):
    assert _kinds(graph, _claim("item", "a rusty key"), _claim("character")) == []
    assert _kinds(graph, _claim("secret", LEADER), _claim("secret", LEADER)) == [
        "secret"
    ]


def test_the_catalog_lists_names_aliases_and_descriptions(graph):
    catalog = action_catalog(graph, 6)
    assert "- Drowned Ledger: The real accounts." in catalog
    assert "- Old Maren (also: the ferryman): Ferryman who knows every tide." in catalog
    assert "- Isolde Fenn: Nervous clerk at the Customs House." in catalog
    assert f"- {LEADER}" in catalog
    assert "Leads the Gull Syndicate." not in catalog  # Quell's hidden note


async def test_the_reader_sends_the_action_and_the_names(fake_llm):
    reading = ActionReading(claims=[_claim("item", "Drowned Ledger")])
    prompts = fake_llm(
        lambda: ModelResponse(parts=[TextPart(reading.model_dump_json())])
    )

    result = await read_action(
        "Bran shows Joss the ledger.", "Items:\n- Drowned Ledger"
    )

    assert result == reading
    assert "Bran shows Joss the ledger." in prompts[0]
    assert "- Drowned Ledger" in prompts[0]


# --- In the game loop -----------------------------------------------------------------


@pytest.fixture
def brinewater(monkeypatch):
    """The evaluation save in memory, with saving and rendering switched off."""
    scenario, saved = build_fixture()
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(game, "get_scenario_from_game", lambda game_id: scenario)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)

    async def voiceover(*args):
        return None

    monkeypatch.setattr(scenes, "shared_image_generator", lambda: object())
    monkeypatch.setattr(scenes, "generate_scene_image_sync", lambda *a: None)
    monkeypatch.setattr(scenes, "generate_scene_voiceover", voiceover)
    monkeypatch.setattr(
        scenes,
        "_process_scene_assets",
        lambda g, s, p, existing, gen, a: (existing, []),
    )
    return saved


def _scene_reply() -> ModelResponse:
    scene = GeneratedScene(
        scene_text="Bran pats his coat: no ledger.",
        visual_description="Bran at the lantern.",
        prompt=PromptType(type="action", prompt_text="What now?"),
    )
    return ModelResponse(parts=[TextPart(scene.model_dump_json())])


async def test_the_scene_prompt_gets_the_notes_and_the_save_keeps_them(
    fake_llm, brinewater, monkeypatch
):
    async def read(action, catalog):
        return ActionReading(claims=[_claim("item", "Drowned Ledger")])

    monkeypatch.setattr(game, "read_action", read)
    prompts = fake_llm(_scene_reply)

    scene = await game.advance_scene(brinewater.id, "Bran shows Joss the ledger.")

    assert "THE GAME CHECKED THIS ACTION AGAINST WORLD STATE" in prompts[0]
    assert "no one in the party carries it" in prompts[0]
    assert scene is not None and scene.action_check is not None
    assert [n.kind for n in scene.action_check.notes] == ["item"]

    from generated_adventures.webapp.services import game_flow

    lines = game_flow.get_turn_log(brinewater.id, 7)
    assert lines[0].kind == "action"


async def test_an_unreadable_action_still_gets_its_scene(
    fake_llm, brinewater, monkeypatch
):
    async def read(action, catalog):
        raise GenerationError("no usable reply")

    monkeypatch.setattr(game, "read_action", read)
    prompts = fake_llm(_scene_reply)

    scene = await game.advance_scene(brinewater.id, "Bran shows Joss the ledger.")

    assert scene is not None and scene.action_check is None
    assert "THE GAME CHECKED THIS ACTION" not in prompts[0]
