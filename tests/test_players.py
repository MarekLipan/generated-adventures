"""AI companions: an agent plays a hero with only what the players know."""

import pytest
from eval_fixture import build_fixture
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile

from generated_adventures.core import game, llm, persistence
from generated_adventures.core.generation import players
from generated_adventures.core.knowledge.sample import sample_graph
from generated_adventures.core.knowledge.view import party_map_text
from generated_adventures.core.models import PromptType


@pytest.fixture
def table(monkeypatch):
    """The evaluation game after scene 6, with Bran Holt played by an AI."""
    scenario, saved = build_fixture()
    saved.characters[1].played_by_ai = True
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(game, "get_scenario_from_game", lambda game_id: scenario)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)
    return scenario, saved


def _agent(
    monkeypatch, answer: str, use_tools: bool = True, offered: list | None = None
) -> list[str]:
    """A fake model that calls every tool it is given once, then answers.
    Returns everything it was sent: prompts and tool results. ``offered``
    collects the names of the tools it was given."""
    received: list[str] = []

    def model(messages, info):
        if offered is not None:
            offered.extend(t.name for t in info.function_tools)
        for message in messages:
            for part in message.parts:
                if isinstance(getattr(part, "content", None), str):
                    received.append(part.content)
        if (
            use_tools
            and info.function_tools
            and not any(
                isinstance(p, ToolReturnPart) for m in messages for p in m.parts
            )
        ):
            return ModelResponse(
                parts=[ToolCallPart(t.name, {}) for t in info.function_tools]
            )
        return ModelResponse(parts=[TextPart(f'{{"move": "{answer}"}}')])

    fake = FunctionModel(model, profile=ModelProfile(supports_json_schema_output=True))
    monkeypatch.setattr(llm, "get_text_model", lambda: fake)
    return received


def test_the_story_map_text_holds_only_what_the_party_found():
    graph = sample_graph()
    text = party_map_text(graph, 6)
    assert "Old Lighthouse (the party is here)" in text
    for node in graph.nodes.values():
        if node.hidden_note:
            assert node.hidden_note not in text
        if node.type != "hero" and not node.discovered_at(6):
            assert node.name not in text, node.name


async def test_an_ai_companion_never_sees_the_plot(table, monkeypatch):
    scenario, saved = table
    received = _agent(monkeypatch, "I ask Joss who keeps the lighthouse log.")

    move = await game.ai_move(saved.id, "Bran")

    assert move == "I ask Joss who keeps the lighthouse log."
    seen = "\n".join(received)
    assert "Brinewater is a fog-bound harbour town" in seen  # the setting
    assert "Signal Lantern" in seen  # the story map
    assert "Bran Holt" in seen and "Mira Quill" in seen  # the party's sheets
    graph = saved.world_graph
    for node in graph.nodes.values():
        if node.hidden_note:
            assert node.hidden_note not in seen
        if node.type == "secret" and not node.discovered_at(6):
            assert node.name not in seen, node.name
    assert "## Secrets" not in seen and "WORLD STATE" not in seen
    assert scenario.dm_notes not in seen


async def test_only_a_dice_check_gives_the_agent_a_tool(table, monkeypatch):
    _, saved = table
    offered: list[str] = []
    _agent(monkeypatch, "I ask Joss about the lantern.", offered=offered)
    await game.ai_move(saved.id, "Bran Holt")
    assert offered == []  # what it needs every turn is in the prompt

    saved.scenes[-1].prompt = PromptType(
        type="dice_check",
        dice_type="d6",
        target_character="Bran Holt",
        prompt_text="Bran, roll to climb the wet rocks.",
    )
    await game.ai_move(saved.id, "Bran Holt")
    assert set(offered) == {"roll_dice"}


async def test_the_game_keeps_the_roll_not_what_the_agent_claims(table, monkeypatch):
    _, saved = table
    saved.scenes[-1].prompt = PromptType(
        type="dice_check",
        dice_type="d6",
        target_character="Bran Holt",
        prompt_text="Bran, roll to climb the wet rocks.",
    )
    _agent(monkeypatch, "I rolled a 20!")

    move = await game.ai_move(saved.id, "Bran Holt")

    assert move in {str(n) for n in range(1, 7)}


async def test_a_companion_that_never_rolls_gets_the_games_roll(table, monkeypatch):
    _, saved = table
    saved.scenes[-1].prompt = PromptType(
        type="dice_check",
        dice_type="d10",
        target_character="Bran Holt",
        prompt_text="Bran, roll to spot the boat.",
    )
    _agent(monkeypatch, "7", use_tools=False)

    move = await game.ai_move(saved.id, "Bran Holt")

    assert move in {str(n) for n in range(1, 11)}


async def test_a_party_choice_is_one_of_the_options(table, monkeypatch):
    _, saved = table
    options = ["Wait for the night ferry", "Search Maren's hut"]
    saved.scenes[-1].prompt = PromptType(
        type="party_choice", prompt_text="What does the party do?", options=options
    )
    _agent(monkeypatch, "search maren's hut.")

    assert await game.ai_move(saved.id, "Bran Holt") == "Search Maren's hut"


async def test_only_heroes_played_by_ai_get_a_move(table, monkeypatch):
    _, saved = table
    _agent(monkeypatch, "anything")
    assert await game.ai_move(saved.id, "Mira Quill") is None


def test_unmatched_choices_fall_back_to_the_first_option():
    assert players._closest_option("let's do neither", ["A", "B"]) == "A"
