"""Scene framing: the writer's in-frame subjects become boxed, referenced subjects,
and FLUX 3 receives them as the structured caption it was trained on.

No model is loaded; the captions are plain text.
"""

import json
from typing import Literal, cast

from pydantic import TypeAdapter

from generated_adventures.core import media
from generated_adventures.core.flux3_backend import (
    cite,
    layout_boxes,
    portrait_caption,
    scene_caption,
    subject_ids,
)
from generated_adventures.core.image_backends import ImageGenerator, SceneSubject
from generated_adventures.core.models import Asset, ImageSubject, ImgSubject

STYLE = "hand-painted card art"


def _rows(caption: str) -> list[dict]:
    return json.loads(caption[caption.rindex(" [{") + 1 :])


# --- The scene writer's boxes ---------------------------------------------------


def test_a_bad_box_from_the_writer_is_dropped_not_fatal():
    assert ImageSubject(name="Kaelo", box=[0, 500.4, 1000, 1000]).box == [
        0,
        500,
        1000,
        1000,
    ]
    assert (
        ImageSubject(name="Kaelo", box=[500, 0, 100, 1000]).box is None
    )  # upside down
    assert ImageSubject(name="Kaelo", box=[0, 0, 1200, 900]).box is None  # off the grid
    assert ImageSubject(name="Kaelo", box=[1, 2, 3]).box is None
    # A bare name still works.
    assert TypeAdapter(ImgSubject).validate_python("Kaelo").box is None


# --- Matching subjects to assets --------------------------------------------------


def _assets(tmp_path):
    def asset(id_, name, type_: Literal["npc", "object"] = "npc"):
        path = tmp_path / f"{id_}.png"
        path.write_bytes(b"png")
        return Asset(
            id=id_,
            name=name,
            type=type_,
            description=f"{name}'s look",
            image_path=str(path),
        )

    return {
        "player_marek": asset("player_marek", "Marek"),
        "kaelo": asset("kaelo", "Kaelo the Scavenger"),
        "key": asset("key", "Iron Cellar Key", "object"),
    }


def test_framed_subjects_keep_actions_boxes_and_unknown_names(tmp_path):
    assets = _assets(tmp_path)
    framed = media.frame_subjects(
        [
            ImageSubject(
                name="Kaelo the Scavenger", action="looms", box=[0, 500, 1000, 1000]
            ),
            ImageSubject(name="Marek", action="stares up"),
            ImageSubject(name="Elias", action="grips the bars"),
        ],
        assets,
        ["player_marek", "kaelo"],
    )
    assert [(f.name, f.asset_id) for f in framed] == [
        ("Kaelo the Scavenger", "kaelo"),
        ("Marek", "player_marek"),
        ("Elias", None),  # no asset: drawn from text alone
    ]
    assert framed[0].action == "looms" and framed[0].box == [0, 500, 1000, 1000]


def test_no_direction_frames_every_visible_asset_and_empty_frames_none(tmp_path):
    assets = _assets(tmp_path)
    assert [f.asset_id for f in media.frame_subjects(None, assets, ["kaelo"])] == [
        "kaelo"
    ]
    assert media.frame_subjects([], assets, ["kaelo"]) == []


def test_scene_image_request_links_each_subject_to_its_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "SCENE_IMAGE_DIR", tmp_path / "scenes")
    monkeypatch.setattr(media, "media_path", lambda url: media.pathlib.Path(url))
    monkeypatch.setattr(media.settings, "IMAGE_MAX_SCENE_REFERENCES", 1)
    assets = _assets(tmp_path)
    seen = {}

    class Backend:
        def generate_scene_image(self, prompt, output_path, **kwargs):
            seen.update(kwargs, prompt=prompt)
            return output_path

    media.generate_scene_image_sync(
        cast(ImageGenerator, Backend()),
        "game-1",
        3,
        "text",
        "Kaelo looms over Marek.",
        [],
        "The Beacon",
        assets=assets,
        framed=[
            media.FramedSubject("Kaelo the Scavenger", "looms", None, "kaelo"),
            media.FramedSubject(
                "Marek", "stares up", [400, 70, 930, 330], "player_marek"
            ),
        ],
    )

    # One reference allowed: the hero wins it; Kaelo is still drawn, from text.
    assert seen["reference_images"] == [tmp_path / "player_marek.png"]
    kaelo, marek = seen["subjects"]
    assert (kaelo.reference, kaelo.description) == (None, "Kaelo the Scavenger's look")
    assert (marek.reference, marek.box) == (0, [400, 70, 930, 330])


# --- FLUX 3 captions --------------------------------------------------------------


def test_scene_caption_cites_each_subject_and_boxes_it():
    caption = scene_caption(
        "Kaelo the Scavenger looms at the door while Marek's net trails as Marek "
        "stares up.",
        [
            SceneSubject(
                name="Kaelo the Scavenger",
                description="a hulking wrecker",
                action="blocking the door",
                box=[0, 500, 1000, 1000],
                reference=1,
            ),
            SceneSubject(name="Marek", box=[400, 70, 930, 330], reference=0),
        ],
        STYLE,
    )

    assert caption.startswith(f"Create a fantasy illustration in this style: {STYLE}.")
    # Ids are numbered left to right; possessives are skipped when citing.
    assert "Kaelo the Scavenger <person_2> from <ref_image_1> looms" in caption
    assert "Marek's net trails as Marek <person_1> from <ref_image_0> stares" in caption
    kaelo, marek = _rows(caption)
    assert kaelo == {
        "id": "person_2",
        "from": "ref_image_1",
        "src_bbox": [40, 150, 990, 850],
        "tgt_bbox": [0, 500, 1000, 1000],
        "desc": "Kaelo the Scavenger, a hulking wrecker; blocking the door; "
        "looks exactly as in ref_image_1.",
    }
    assert marek["from"] == "ref_image_0" and marek["tgt_bbox"] == [400, 70, 930, 330]


def test_a_subject_without_a_reference_is_new_content():
    caption = scene_caption(
        "A cellar.",
        [
            SceneSubject(name="Marek", reference=0, box=[300, 0, 1000, 400]),
            SceneSubject(
                name="Elias", action="grips the bars", box=[100, 400, 900, 700]
            ),
        ],
        STYLE,
    )
    assert (
        "In the frame: Marek <person_1> from <ref_image_0>; Elias <person_2> grips"
        in caption
    )
    elias = _rows(caption)[1]
    assert (elias["from"], elias["src_bbox"]) == ("target", None)


def test_without_references_the_boxes_use_the_text_to_image_form():
    caption = scene_caption(
        "A watchtower.",
        [SceneSubject(name="Watchtower", kind="object", box=[0, 300, 900, 700])],
        STYLE,
    )
    assert _rows(caption) == [
        {"id": "object_1", "bbox": [0, 300, 900, 700], "desc": "Watchtower."}
    ]
    assert "keeps the face" not in caption


def test_an_empty_shot_is_a_plain_caption():
    assert scene_caption("A storm  over\nthe sea.", [], STYLE) == (
        f"Create a fantasy illustration in this style: {STYLE}. A storm over the sea."
    )


def test_subjects_without_boxes_get_side_by_side_defaults():
    subjects = [SceneSubject(name="A"), SceneSubject(name="B", box=[5, 5, 1, 1])]
    assert layout_boxes(subjects) == [[150, 0, 1000, 500], [150, 500, 1000, 1000]]
    assert subject_ids(subjects) == ["person_1", "person_2"]


def test_cite_falls_back_to_the_first_name_and_reports_a_miss():
    assert cite("Kaelo sneers.", "Kaelo the Scavenger", "<person_1>") == (
        "Kaelo <person_1> sneers.",
        True,
    )
    assert cite("Nobody here.", "Marek", "<person_1>") == ("Nobody here.", False)


def test_portrait_captions():
    assert "of the person from the first image" in portrait_caption(
        "A squid-catcher.", STYLE, from_photo=True
    )
    assert portrait_caption("A squid-catcher.", STYLE, from_photo=False).endswith(
        "on a plain neutral background: A squid-catcher."
    )
