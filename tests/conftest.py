"""Shared test fixtures."""

import json
import pathlib

import pytest
from eval_fixture import build_fixture
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile

from generated_adventures.core import chair, game, game_log, llm, persistence
from generated_adventures.core.generation import scenes
from generated_adventures.core.knowledge.actions import ActionReading
from generated_adventures.core.models import Character


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path, monkeypatch):
    """Keep test runs out of the real data/logs; returns the temporary log folder."""
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(game_log, "GAME_LOG_DIR", log_dir / "games")
    monkeypatch.setattr(game_log, "NO_GAME_LOG", log_dir / "no-game.log")
    return log_dir


@pytest.fixture(autouse=True)
def no_real_text_model(request, monkeypatch):
    """Only tests marked live reach the real text model; the rest stub it (fake_llm)
    or the step that calls it, so a test run spends no quota and needs no network."""
    if request.node.get_closest_marker("live"):
        return

    def refuse():
        raise RuntimeError(
            "This test called the real text model: stub it, or mark the test live."
        )

    monkeypatch.setattr(llm, "get_text_model", refuse)


@pytest.fixture
def no_rendering(monkeypatch):
    """Stub image, narration and asset-portrait rendering; record what was rendered."""
    rendered = {}

    def image(generator, game_id, scene_id, *args):
        rendered["image"] = (game_id, scene_id)
        return pathlib.Path(f"scene_{scene_id:03d}.png")

    async def voiceover(game_id, scene_id, *args):
        rendered["voice"] = (game_id, scene_id)
        return pathlib.Path(f"scene_{scene_id:03d}.wav")

    def assets(game_id, scene_id, present, existing, generator, art_style):
        return existing, []

    monkeypatch.setattr(scenes, "shared_image_generator", lambda: object())
    monkeypatch.setattr(scenes, "generate_scene_image_sync", image)
    monkeypatch.setattr(scenes, "generate_scene_voiceover", voiceover)
    monkeypatch.setattr(scenes, "_process_scene_assets", assets)
    return rendered


@pytest.fixture
def make_character():
    """Build a valid Character; pass keyword overrides for the fields under test."""

    def _make(name: str = "Test Hero", **overrides) -> Character:
        fields = {
            "name": name,
            "backstory": "A former caravan guard.",
            "appearance": "Tall, scarred, in a weathered leather coat.",
            "personality": "Dry humor, fiercely loyal.",
            "strength": 12,
            "intelligence": 12,
            "agility": 12,
            "maximum_health": 100,
            "current_health": 100,
        }
        fields.update(overrides)
        return Character(**fields)

    return _make


@pytest.fixture
def fake_llm(monkeypatch):
    """Route the generator's text model to a function; returns the captured prompts.

    Call it with a zero-argument function that returns a ModelResponse (or raises).
    """
    prompts: list[str] = []

    def install(reply):
        def fn(messages, info):
            prompts.append(messages[-1].parts[-1].content)
            return reply()

        # The generator uses NativeOutput, which needs a model that advertises
        # JSON-schema output.
        model = FunctionModel(
            fn, profile=ModelProfile(supports_json_schema_output=True)
        )
        monkeypatch.setattr(llm, "get_text_model", lambda: model)
        return prompts

    return install


# --- The table: the eval game with an AI companion, and a scripted model ----------


@pytest.fixture
def table(monkeypatch):
    """The evaluation game after scene 6: Bran Holt is an AI companion."""
    scenario, saved = build_fixture()
    saved.characters[1].played_by_ai = True
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(game, "get_scenario_from_game", lambda game_id: scenario)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)

    async def read(action, catalog):
        return ActionReading()

    monkeypatch.setattr(game, "read_action", read)
    return saved


class Script:
    """A fake model: a companion's move makes ``calls`` in turn, then answers."""

    def __init__(self, monkeypatch, calls: list[tuple[str, dict]]):
        self.calls = list(calls)
        self.prompts: dict[str, list[str]] = {"gm": [], "move": [], "reply": []}
        self.offered: list[list[str]] = []
        self.heard: list[str] = []  # what the tools answered
        fake = FunctionModel(
            self.model, profile=ModelProfile(supports_json_schema_output=True)
        )
        monkeypatch.setattr(llm, "get_text_model", lambda: fake)

    def model(self, messages, info):
        first = messages[0].parts[0].content
        if first.startswith("You are the game master"):
            self.prompts["gm"].append(first)
            return _json(answer="Barely: you'd have to leave your pack behind.")
        if " SAYS TO " in first:
            self.prompts["reply"].append(first)
            self.offered.append([t.name for t in info.function_tools])
            return _json(reply="I'll keep Joss talking.")
        self.prompts["move"].append(first)
        self.offered.append([t.name for t in info.function_tools])
        self.heard += [
            str(p.content) for p in messages[-1].parts if isinstance(p, ToolReturnPart)
        ]
        if self.calls:
            name, args = self.calls.pop(0)
            return ModelResponse(parts=[ToolCallPart(name, args)])
        returned = [
            p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)
        ]
        return _json(move=f"I climb in. ({len(returned)} answers heard)")


def _json(**fields) -> ModelResponse:
    return ModelResponse(parts=[TextPart(json.dumps(fields))])


@pytest.fixture
def scripted(monkeypatch):
    """Install a Script as the text model: script(calls) -> the Script."""
    return lambda calls: Script(monkeypatch, calls)


@pytest.fixture
def gm_chair(monkeypatch):
    """A fresh, empty game master's chair (see core/chair.py)."""
    fresh = chair.Chair("game master")
    monkeypatch.setattr(chair, "GAME_MASTER", fresh)
    return fresh
