"""A hero's apparent age reaches every prompt that describes them.

With a player photo, the hero's appearance leaves out the face, and the text model
never sees the photo, so without a stated age the scenes guessed it (one hero came
out old in scene 2).
"""

import pathlib

from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import game, persistence, prompts
from generated_adventures.core.generation import scenes
from generated_adventures.core.models import (
    Character,
    Game,
    GeneratedArchetype,
    GeneratedScene,
    PromptType,
)


def test_old_saves_have_no_age_and_keep_their_description(make_character):
    hero = Character.model_validate(make_character("Lyra").model_dump(exclude={"age"}))
    assert hero.age == "unspecified"
    assert prompts.hero_look("A tall ranger.", hero.age) == "A tall ranger."


def test_look_starts_with_the_age():
    assert prompts.hero_look("A tall ranger.", "adult") == (
        "In their thirties. A tall ranger."
    )


def test_portrait_prompt_states_the_age_with_and_without_a_photo():
    archetype = GeneratedArchetype(
        name="The Warden",
        role="Fighter",
        hook="Holds the line.",
        concept="Plate armour.",
    )
    for has_photo in (True, False):
        text = prompts.build_hero_portrait_prompt(
            "Lyra", archetype, has_photo, age="middle-aged"
        )
        assert "in their forties or fifties" in text
    assert "The hero is" not in prompts.build_hero_portrait_prompt(
        "Lyra", archetype, True
    )


def test_portrait_prompt_states_the_gender_with_and_without_a_photo():
    archetype = GeneratedArchetype(
        name="The Pot-Hand",
        role="Face",
        hook="Hears every rumour.",
        concept="A stained serving apron.",
    )
    for has_photo in (True, False):
        text = prompts.build_hero_portrait_prompt(
            "Tansy", archetype, has_photo, age="young", gender="female"
        )
        assert "The hero is a woman in their twenties." in text
    assert prompts.hero_person("nonbinary", "unspecified").startswith("an androgynous")


async def test_scene_prompt_lists_the_age_on_the_character_sheet(
    fake_llm, make_character, monkeypatch
):
    reply = GeneratedScene(
        scene_text="Lyra waits by the gate.",
        visual_description="A ranger at a gate.",
        prompt=PromptType(type="action", prompt_text="What now?"),
    )
    seen = fake_llm(lambda: ModelResponse(parts=[TextPart(reply.model_dump_json())]))
    monkeypatch.setattr(scenes, "shared_image_generator", lambda: object())
    monkeypatch.setattr(
        scenes, "generate_scene_image_sync", lambda *a: pathlib.Path("s.png")
    )

    async def no_voice(*args):
        return None

    monkeypatch.setattr(scenes, "generate_scene_voiceover", no_voice)
    monkeypatch.setattr(
        scenes,
        "_process_scene_assets",
        lambda g, s, p, existing, gen, a: (existing, []),
    )

    await scenes.generate_next_scene(
        game_id="g1",
        scenario_name="The Gate",
        scenario_details="## The Setting\nA gate.",
        characters=[make_character("Lyra", age="young"), make_character("Bram")],
        last_scene_id=1,
        player_action="We wait.",
        conversation_history=[],
        existing_assets={},
        existing_locations={},
    )

    assert "- Age: in their twenties" in seen[-1]
    assert seen[-1].count("- Age:") == 1  # Bram has no age set


def test_party_image_description_carries_the_age(make_character, monkeypatch):
    saved = Game(players=1, characters=[make_character("Lyra", age="older")])
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)

    game.convert_party_characters_to_assets(saved.id)

    assert saved.assets["player_lyra"].description.startswith(
        "In their sixties or older."
    )
