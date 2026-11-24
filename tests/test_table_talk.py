"""Table talk: an AI companion asks the game master or talks to the party first.

The `scripted` fixture (tests/conftest.py) is a fake model playing every agent.
"""

import asyncio

import pytest

from generated_adventures.core import game
from generated_adventures.core.generation import scenes
from generated_adventures.core.models import GAME_MASTER, PromptType
from generated_adventures.webapp.services import game_flow

ASK = ("ask_game_master", {"question": "Is the window big enough to climb through?"})


async def test_a_companion_asks_the_game_master_and_the_answer_is_canon(
    table, scripted, monkeypatch
):
    script = scripted([ASK])

    move = await game.ai_move(table.id, "Bran Holt")

    assert move == "I climb in. (1 answers heard)"
    talk = table.scenes[-1].table_talk
    assert [(t.speaker, t.to) for t in talk] == [("Bran Holt", GAME_MASTER)]
    assert talk[0].reply == "Barely: you'd have to leave your pack behind."
    assert table.characters[1].gm_questions == 1  # one spent of 2
    # The game master answers from WORLD STATE; the companion never sees it.
    assert "WORLD STATE" in script.prompts["gm"][0]
    assert all("WORLD STATE" not in p for p in script.prompts["move"])

    seen = {}

    async def writes_a_scene(**kwargs):
        seen.update(kwargs)
        scene = scenes._make_scene(
            7, "You squeeze in.", PromptType(type="action", prompt_text="?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", writes_a_scene)
    await game.advance_scene(table.id, move)
    assert seen["table_talk"] == talk  # the next scene must keep to the answer


async def test_with_no_questions_left_the_tool_is_gone(table, scripted):
    table.characters[1].gm_questions = 0
    script = scripted([])

    await game.ai_move(table.id, "Bran Holt")

    assert "ask_game_master" not in script.offered[0]
    assert "ask_game_master" not in script.prompts["move"][0]


async def test_a_companion_talks_to_another_companion_who_answers_once(table, scripted):
    table.characters[0].played_by_ai = True  # Mira is an AI companion too
    script = scripted([("talk_to", {"hero_name": "Mira", "message": "Distract Joss?"})])

    await game.ai_move(table.id, "Bran Holt")

    talk = table.scenes[-1].table_talk[0]
    assert (talk.speaker, talk.to, talk.reply) == (
        "Bran Holt",
        "Mira Quill",
        "I'll keep Joss talking.",
    )
    assert script.offered[1] == []  # a reply has no tools: no talking in circles


async def test_a_companion_asks_a_person_and_waits_for_the_answer(table, scripted):
    asked = []

    async def ask_person(speaker, hero, message):
        asked.append((speaker, hero, message))
        return "Yes, go."

    scripted([("talk_to", {"hero_name": "Mira Quill", "message": "Ready?"})])

    await game.ai_move(table.id, "Bran Holt", ask_person=ask_person)

    assert asked == [("Bran Holt", "Mira Quill", "Ready?")]
    assert table.scenes[-1].table_talk[0].reply == "Yes, go."


async def test_without_a_way_to_ask_people_only_companions_are_offered(table, scripted):
    script = scripted([])
    await game.ai_move(table.id, "Bran Holt")  # Mira is played by a person
    assert "talk_to" not in script.offered[0]


async def test_talking_to_someone_not_in_the_party_is_sent_back(table, scripted):
    table.characters[0].played_by_ai = True
    script = scripted(
        [("talk_to", {"hero_name": "Marra", "message": "Hello?"})],
    )

    await game.ai_move(table.id, "Bran Holt")

    assert script.heard == ["You can talk to: Mira Quill."]
    assert table.scenes[-1].table_talk == []


async def test_talk_stops_after_its_limit_in_one_move(table, scripted):
    table.characters[0].played_by_ai = True
    talk = ("talk_to", {"hero_name": "Mira Quill", "message": "And now?"})
    script = scripted([talk] * game.TALKS_PER_MOVE)

    await game.ai_move(table.id, "Bran Holt")

    moves = [o for o in script.offered if o]  # the move's steps, not the replies
    assert "talk_to" in moves[0] and "talk_to" not in moves[-1]


async def test_a_person_asks_the_game_master_from_the_same_bank(table, scripted):
    scripted([])
    mira = table.characters[0]
    mira.gm_questions = 1

    answer = await game.ask_game_master(table.id, "Mira", "Is Joss armed?")

    assert answer.startswith("Barely")
    assert mira.gm_questions == 0
    with pytest.raises(ValueError, match="no questions left"):
        await game.ask_game_master(table.id, "Mira", "And now?")


def test_questions_refill_every_few_scenes_up_to_the_cap(table):
    bran = table.characters[1]
    bran.gm_questions = game.QUESTIONS_CAP - 1
    game._refill_questions(table, game.QUESTIONS_REFILL_EVERY + 1)
    assert bran.gm_questions == game.QUESTIONS_CAP - 1  # not a refill scene
    game._refill_questions(table, game.QUESTIONS_REFILL_EVERY)
    game._refill_questions(table, game.QUESTIONS_REFILL_EVERY * 2)
    assert bran.gm_questions == game.QUESTIONS_CAP


# --- The move belongs to the game, not to a browser tab ------------------------------


async def test_two_pages_asking_for_a_move_get_the_same_one(table, scripted):
    script = scripted([])

    first, second = await asyncio.gather(
        game_flow.ai_move(table.id, "Bran Holt"),
        game_flow.ai_move(table.id, "Bran Holt"),
    )

    assert first == second
    assert len(script.prompts["move"]) == 1  # one move, not two


async def test_a_question_for_a_person_waits_until_answered(table, scripted):
    scripted([("talk_to", {"hero_name": "Mira", "message": "Ready?"})])
    move = asyncio.create_task(game_flow.ai_move(table.id, "Bran Holt"))
    scene = table.scenes[-1]
    while not game_flow.waiting_for_person(table.id, scene.id, 0):
        await asyncio.sleep(0.01)
    assert not move.done()

    game_flow.answer_person(table.id, scene.id, 0, "Yes, go.")

    assert await move == "I climb in. (1 answers heard)"
    assert scene.table_talk[0].reply == "Yes, go."
    assert not game_flow.waiting_for_person(table.id, scene.id, 0)
