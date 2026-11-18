"""Shot types: the writer picks a framing, and the shot places the figures."""

import pathlib
from typing import cast, get_args

import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import media, shots
from generated_adventures.core.generation import scenes
from generated_adventures.core.image_backends import ImageGenerator
from generated_adventures.core.models import Asset, GeneratedScene, PromptType
from generated_adventures.core.prompts import build_scene_generation_prompt_rules


def test_every_shot_name_has_a_shot():
    assert set(shots.SHOTS) == set(get_args(shots.ShotName))


@pytest.mark.parametrize("name", list(shots.SHOTS))
@pytest.mark.parametrize("count", [0, 1, 2, 3, 5])
def test_every_layout_stays_on_the_grid(name, count):
    placed = shots.layout(name, count)
    if name == "custom":
        assert placed is None
        return
    assert placed is not None and len(placed) == count
    for (top, left, bottom, right), _note in placed:
        assert 0 <= top < bottom <= 1000 and 0 <= left < right <= 1000


def test_a_looming_threat_is_big_in_front_and_its_target_small_behind():
    (threat, threat_note), (hero, _) = shots.layout("looming_threat", 2) or []
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    assert area(threat) > 3 * area(hero)
    assert threat[2] == 1000 and threat[3] == 1000  # cut off by the frame corner
    assert "seen from below" in threat_note


def test_custom_and_unknown_shots_leave_the_boxes_to_the_writer():
    assert shots.layout("custom", 2) is None
    assert shots.layout("dutch_angle", 2) is None
    assert shots.layout(None, 2) is None
    assert shots.camera("custom") == shots.camera(None) == ""


def test_an_unknown_shot_from_the_writer_is_dropped():
    def scene(shot):
        return GeneratedScene.model_validate(
            {
                "scene_text": "x",
                "visual_description": "y",
                "prompt": {"type": "action", "prompt_text": "?"},
                "shot": shot,
            }
        )

    assert scene("clash").shot == "clash"
    assert scene("dutch_angle").shot is None


def test_the_writer_sees_the_menu_and_its_recent_shots():
    rules = build_scene_generation_prompt_rules()
    assert "<<SHOT MENU>>" not in rules
    assert "- over_the_shoulder: a conversation" in rules
    assert "1) the threat; 2) whoever faces it" in rules

    note = shots.recent_shots_note(["close_up", None, "clash", "group", "clash"])
    assert "(oldest first): clash, group, clash." in note
    assert shots.recent_shots_note([None]) == ""


def test_the_shot_places_the_subjects_and_sets_the_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "SCENE_IMAGE_DIR", tmp_path)
    portrait = tmp_path / "kaelo.png"
    portrait.write_bytes(b"png")
    monkeypatch.setattr(media, "media_path", lambda url: pathlib.Path(url))
    assets = {
        "kaelo": Asset(
            id="kaelo",
            name="Kaelo",
            type="npc",
            description="a wrecker",
            image_path=str(portrait),
        )
    }
    seen = {}

    class Backend:
        def generate_scene_image(self, prompt, output_path, **kwargs):
            seen.update(kwargs, prompt=prompt)
            return output_path

    media.generate_scene_image_sync(
        cast(ImageGenerator, Backend()),
        "g1",
        2,
        "text",
        "Kaelo blocks the door.",
        [],
        "The Beacon",
        assets=assets,
        framed=[
            media.FramedSubject("Kaelo", "sneering", [0, 0, 10, 10], "kaelo"),
            media.FramedSubject("Marek", "staring up"),
        ],
        shot="looming_threat",
    )

    assert seen["prompt"].startswith("Low-angle shot from near the ground")
    kaelo, marek = seen["subjects"]
    assert kaelo.box == [0, 470, 1000, 1000]  # the shot's box, not the writer's
    assert kaelo.action.startswith("sneering, towering in the near foreground")
    assert marek.box == [380, 60, 900, 320]


async def test_scenes_save_their_shot_and_the_next_prompt_lists_it(
    fake_llm, make_character, monkeypatch
):
    rendered = {}

    def image(generator, game_id, scene_id, *args):
        rendered["shot"] = args[-1]
        return pathlib.Path(f"scene_{scene_id:03d}.png")

    async def voiceover(*args):
        return None

    monkeypatch.setattr(scenes, "shared_image_generator", lambda: object())
    monkeypatch.setattr(scenes, "generate_scene_image_sync", image)
    monkeypatch.setattr(scenes, "generate_scene_voiceover", voiceover)
    monkeypatch.setattr(scenes, "_process_scene_assets", lambda *a: (a[3], []))
    reply = GeneratedScene(
        scene_text="Kaelo bars the door.",
        visual_description="Kaelo looms over Lyra.",
        prompt=PromptType(type="action", prompt_text="What now?"),
        shot="looming_threat",
    )
    prompts = fake_llm(lambda: ModelResponse(parts=[TextPart(reply.model_dump_json())]))

    scene, _, _, _ = await scenes.generate_next_scene(
        game_id="g1",
        scenario_name="The Beacon",
        scenario_details="## The Setting\nA lighthouse.",
        characters=[make_character("Lyra")],
        last_scene_id=1,
        player_action="Lyra knocks.",
        conversation_history=[
            {"scene_id": 1, "scene_text": "A pier.", "shot": "establishing"}
        ],
        existing_assets={},
        existing_locations={},
    )

    assert scene.shot == rendered["shot"] == "looming_threat"
    assert "RECENT ILLUSTRATION SHOTS (oldest first): establishing." in prompts[0]
