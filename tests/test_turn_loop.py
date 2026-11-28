"""The per-turn loop: a scene's report is checked, retried once, applied and logged.

The LLM is a FunctionModel and rendering is stubbed. The game runs on the
evaluation save (scripts/eval_fixture.py), the Brinewater mystery after scene 6.
"""

import pathlib

import pytest
from eval_fixture import build_fixture
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import game, persistence
from generated_adventures.core.generation import scenes
from generated_adventures.core.knowledge.actions import ActionReading
from generated_adventures.core.knowledge.turns import FactChange
from generated_adventures.core.models import (
    GeneratedScene,
    NarrationSegment,
    PromptType,
)

LEADER = "Harbourmaster Quell leads the Gull Syndicate"


def _scene(text: str, **fields) -> GeneratedScene:
    return GeneratedScene(
        scene_text=text,
        visual_description="Joss at the lantern.",
        prompt=PromptType(type="action", prompt_text="What now?"),
        **fields,
    )


@pytest.fixture(autouse=True)
def nothing_taken_for_granted(monkeypatch):
    """The action reader finds nothing; tests/test_actions.py covers it."""

    async def read(action, catalog):
        return ActionReading()

    monkeypatch.setattr(game, "read_action", read)


@pytest.fixture
def renders(monkeypatch):
    """Stub rendering; count the images made."""
    made = []

    def image(generator, game_id, scene_id, *args):
        made.append(scene_id)
        return pathlib.Path(f"scene_{scene_id:03d}.png")

    async def voiceover(*args):
        return None

    monkeypatch.setattr(scenes, "shared_image_generator", lambda: object())
    monkeypatch.setattr(scenes, "generate_scene_image_sync", image)
    monkeypatch.setattr(scenes, "generate_scene_voiceover", voiceover)
    monkeypatch.setattr(
        scenes,
        "_process_scene_assets",
        lambda g, s, p, existing, gen, a: (existing, []),
    )
    return made


@pytest.fixture
def brinewater(monkeypatch):
    """The evaluation save in memory, with saving switched off."""
    scenario, saved = build_fixture()
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(game, "get_scenario_from_game", lambda game_id: scenario)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)
    return saved


def _replies(fake_llm, *generated: GeneratedScene) -> list[str]:
    """Answer the scene calls in order; returns the prompts the model got."""
    queue = list(generated)
    return fake_llm(
        lambda: ModelResponse(parts=[TextPart(queue.pop(0).model_dump_json())])
    )


async def test_a_leaked_secret_is_asked_for_again_once_before_rendering(
    fake_llm, renders, brinewater
):
    leak = _scene("Joss whispers: Quell runs it all.", secrets_revealed=[LEADER])
    fixed = _scene("Joss shakes his head: he won't say who pays the Syndicate.")
    prompts = _replies(fake_llm, leak, fixed)

    scene = await game.advance_scene(brinewater.id, "Mira asks Joss who leads them.")

    assert len(prompts) == 2
    assert "found problems the players would read" in prompts[1]
    assert LEADER in prompts[1]
    assert scene is not None and scene.text.startswith("Joss shakes his head")
    assert renders == [7]  # one image, for the fixed scene only
    assert scene.graph_log is not None
    assert len(scene.graph_log.retried_for) == 1
    assert scene.graph_log.violations == []


async def test_a_scene_too_long_to_listen_to_is_shortened_once(
    fake_llm, renders, brinewater
):
    prompts = _replies(fake_llm, _scene("word " * 400), _scene("Joss nods."))

    scene = await game.advance_scene(brinewater.id, "Mira waits.")

    assert len(prompts) == 2 and "400 words long" in prompts[1]
    assert scene is not None and scene.text == "Joss nods."
    assert renders == [7]


async def test_a_still_leaking_retry_keeps_the_text_but_not_the_graph_change(
    fake_llm, renders, brinewater
):
    leak = _scene("Joss whispers: Quell runs it all.", secrets_revealed=[LEADER])
    prompts = _replies(fake_llm, leak, leak)

    scene = await game.advance_scene(brinewater.id, "Mira asks Joss who leads them.")

    assert len(prompts) == 2  # only one retry
    assert scene is not None and scene.graph_log is not None
    assert scene.graph_log.violations
    assert brinewater.world_graph.nodes["leader"].discovered_in_scene is None


async def test_accepted_changes_reach_the_graph_and_the_save(
    fake_llm, renders, brinewater
):
    earned = _scene(
        "Mira finds a silver gull in Maren's coat. Maren is the informant.",
        clues_found=["A Syndicate silver gull in Maren's coat"],
        secrets_revealed=["Old Maren is the Syndicate's informant"],
        fact_changes=[
            FactChange(
                subject="Old Maren", kind="attitude", target="party", value="hostile"
            )
        ],
        narration_segments=[
            NarrationSegment(speaker="Old Maren", gender="male", text="Thieves!")
        ],
        summary="Mira found a Syndicate token on Maren.",
    )
    _replies(fake_llm, earned)

    scene = await game.advance_scene(brinewater.id, "Mira searches Maren's coat.")

    graph = brinewater.world_graph
    assert graph.nodes["informant"].discovered_in_scene == 7
    assert graph.nodes["gull_token"].discovered_in_scene == 7
    hostile = {f.object_id for f in graph.edges("attitude") if f.subject_id == "maren"}
    assert hostile == {"mira", "bran"}
    assert (
        scene is not None and scene.summary == "Mira found a Syndicate token on Maren."
    )
    assert scene.graph_log is not None and scene.graph_log.retried_for == []


async def test_an_unearned_victory_falls_back_to_ongoing(fake_llm, renders, brinewater):
    victory = _scene(
        "The council cheers. Brinewater is saved!", game_status="completed"
    )
    _replies(fake_llm, victory, victory)

    scene = await game.advance_scene(brinewater.id, "We go to the council.")

    assert scene is not None and scene.game_status == "ongoing"
    assert scene.graph_log is not None and scene.graph_log.ending_blocked


async def test_the_viewer_turn_log_tells_the_story_of_a_retried_turn(
    fake_llm, renders, brinewater
):
    from generated_adventures.webapp.services import game_flow

    leak = _scene("Joss whispers: Quell runs it all.", secrets_revealed=[LEADER])
    fixed = _scene(
        "Joss points at the docks: watch the ferryman.",
        clues_found=["Joss saw Maren meet masked men"],
        summary="Joss pointed the party to Maren.",
    )
    _replies(fake_llm, leak, fixed)
    await game.advance_scene(brinewater.id, "Mira asks Joss who leads them.")

    lines = game_flow.get_turn_log(brinewater.id, 7)

    assert lines[-1].kind == "context"
    assert lines[-1].text.startswith("WORLD STATE after scene 6")
    assert [(line.kind, line.text) for line in lines[:-1]] == [
        ("summary", "Joss pointed the party to Maren."),
        (
            "retry",
            f"Asked again for: Secret revealed: {LEADER}: the party hasn't earned it: "
            "it can only come out after 'Old Maren is the Syndicate's informant'",
        ),
        ("accepted", "Clue found: Joss saw Maren meet masked men"),
    ]
    # Written by hand: a summary, but no log and no WORLD STATE.
    assert [line.kind for line in game_flow.get_turn_log(brinewater.id, 3)] == [
        "summary"
    ]


async def test_a_failed_retry_keeps_the_first_scene_and_drops_its_leak(
    fake_llm, renders, brinewater
):
    leak = _scene("Joss whispers: Quell runs it all.", secrets_revealed=[LEADER])
    replies = [leak.model_dump_json()] + ['{"scene_text": "and hope, and hope'] * 3
    fake_llm(lambda: ModelResponse(parts=[TextPart(replies.pop(0))]))

    scene = await game.advance_scene(brinewater.id, "Mira asks Joss who leads them.")

    assert scene is not None and scene.text == "Joss whispers: Quell runs it all."
    assert scene.graph_log is not None and scene.graph_log.violations  # left in it
    assert brinewater.world_graph.nodes["leader"].discovered_in_scene is None
    assert renders == [7]


async def test_the_prompt_has_world_state_and_a_shortened_history(
    fake_llm, renders, brinewater
):
    prompts = _replies(fake_llm, _scene("Joss trims the wick."))

    scene = await game.advance_scene(brinewater.id, "We ask Joss about the lantern.")

    prompt = prompts[0]
    assert "WORLD STATE after scene 6" in prompt
    assert "Isolde Fenn: DEAD since scene 5" in prompt
    assert "## Main Quest" in prompt
    assert "## Secrets and Clues" not in prompt  # the plot as written before play
    # Scenes 1-3 as one-line summaries, the last three in full.
    assert (
        "**Scene 1 (summary):** Mira and Bran arrive at the Brinewater Docks" in prompt
    )
    assert "**Scene 3 (summary):**" in prompt
    assert "**Scene 4 (summary):**" not in prompt
    assert "Fog rolls off the marsh" not in prompt  # scene 1's full text
    assert "The spiral stair of the Old Lighthouse" in prompt  # scene 6's
    assert scene is not None and scene.world_state is not None
    assert scene.world_state.startswith("WORLD STATE after scene 6")
