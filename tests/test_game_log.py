"""The game log: every model call and image request, readable, per game."""

import json

from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import game_log, llm


class Reply(BaseModel):
    answer: str


async def test_a_text_call_is_logged_in_full_to_its_game(fake_llm, isolated_logs):
    fake_llm(lambda: ModelResponse(parts=[TextPart(json.dumps({"answer": "Yes"}))]))

    with game_log.for_game("game-1"):
        await llm.text_agent(Reply, role="game master").run("Is the lighthouse dark?")

    log = (isolated_logs / "games" / "game-1.log").read_text(encoding="utf-8")
    assert "Text model:" in log and "→ Reply" in log
    assert "----- user-prompt\nIs the lighthouse dark?" in log
    assert '"answer": "Yes"' in log  # the reply, indented
    assert not (isolated_logs / "no-game.log").exists()


async def test_a_follow_up_logs_only_the_new_messages(fake_llm, isolated_logs):
    fake_llm(lambda: ModelResponse(parts=[TextPart(json.dumps({"answer": "Yes"}))]))
    agent = llm.text_agent(Reply, role="game master")

    with game_log.for_game("game-1"):
        first = await agent.run("First question")
        await agent.run("Fix it", message_history=first.all_messages())

    log = (isolated_logs / "games" / "game-1.log").read_text(encoding="utf-8")
    assert log.count("First question") == 1
    assert "a conversation of 2 earlier message(s)" in log


def test_entries_outside_a_game_go_to_the_shared_log(isolated_logs):
    game_log.record("Scenario", {"notes": "A harbour", "sizes": {"clues": 8}})

    log = (isolated_logs / "no-game.log").read_text(encoding="utf-8")
    assert "Scenario" in log and "----- notes\nA harbour" in log
    assert '"clues": 8' in log


def test_an_explicit_game_id_wins_over_the_current_game(isolated_logs):
    with game_log.for_game("game-1"):
        game_log.record("Player action", {"action": "Run!"}, "game-2")

    assert (isolated_logs / "games" / "game-2.log").exists()
    assert not (isolated_logs / "games" / "game-1.log").exists()
