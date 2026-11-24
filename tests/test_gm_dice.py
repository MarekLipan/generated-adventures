"""The game master's dice: code decides what a roll means."""

import pytest
from eval_fixture import build_fixture

from generated_adventures.core import game, persistence
from generated_adventures.core.generation import scenes
from generated_adventures.core.knowledge import dice
from generated_adventures.core.knowledge.actions import ActionReading
from generated_adventures.core.knowledge.sample import sample_graph
from generated_adventures.core.models import PromptType


@pytest.mark.parametrize(
    ("roll", "difficulty", "outcome"),
    [(3, "easy", "failure"), (4, "easy", "success"), (5, "normal", "failure")]
    + [(6, "normal", "success"), (7, "hard", "failure"), (8, "hard", "success")],
)
def test_a_hidden_check_is_decided_by_its_difficulty(roll, difficulty, outcome):
    assert dice.check("The guard notices", roll, difficulty).endswith(outcome)


def test_a_hostile_character_reacts_worse_than_the_same_roll_from_a_stranger():
    graph = sample_graph()
    # Captain Voss turned hostile toward the party in scene 3.
    assert "neutral toward the party" in dice.reaction(graph, 2, "Voss", (4, 4))
    hostile = dice.reaction(graph, 6, "Captain Voss", (4, 4))
    assert "hostile toward the party" in hostile
    assert "= 6: unfriendly" in hostile
    stranger = dice.reaction(graph, 6, "a passing fisherman", (4, 4))
    assert "no attitude yet" in stranger and "= 8: unsure" in stranger


def test_an_ally_can_be_eager_and_the_dead_do_not_react():
    graph = sample_graph()
    assert "eager" in dice.reaction(graph, 6, "Old Maren", (5, 5))  # 10 + 2
    assert "is dead" in dice.reaction(graph, 6, "Isolde Fenn", (6, 6))


@pytest.fixture
def table(monkeypatch):
    scenario, saved = build_fixture()
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(game, "get_scenario_from_game", lambda game_id: scenario)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)

    async def read(action, catalog):
        return ActionReading()

    monkeypatch.setattr(game, "read_action", read)
    return saved


async def test_the_game_master_rolls_are_kept_on_the_scene(table, monkeypatch):
    async def writes_a_scene(**kwargs):
        hidden_check, reaction_roll = kwargs["gm_tools"]
        hidden_check("Joss hears the party on the stairs", "hard")
        reaction_roll("Joss the Lamplighter")
        scene = scenes._make_scene(
            7, "Joss eyes you.", PromptType(type="action", prompt_text="?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", writes_a_scene)

    scene = await game.advance_scene(table.id, "We climb the stairs quietly.")

    assert scene is not None and len(scene.gm_rolls) == 2
    assert scene.gm_rolls[0].startswith("Joss hears the party on the stairs: d10 =")
    assert scene.gm_rolls[1].startswith("Joss the Lamplighter (")
