"""The GM's desk: read-only MCP tools over saved games, logs and eval runs."""

import json

import pytest
from eval_fixture import build_fixture
from mcp.server.mcpserver.exceptions import ToolError

from generated_adventures import mcp_desk
from generated_adventures.core.models import GAME_MASTER, TableTalk


@pytest.fixture
def desk_data(tmp_path, monkeypatch):
    """The evaluation game saved under a temporary data folder, with a log."""
    scenario, game = build_fixture()
    game.scenes[-2].table_talk = [
        TableTalk(
            speaker="Bran Holt",
            to=GAME_MASTER,
            message="Is the stair safe?",
            reply="Slick, but safe.",
        )
    ]
    game.scenes[-1].gm_rolls = ["Joss hears you: d10 = 3, needs 6+ (normal): failure"]
    root = tmp_path / "data"
    (root / "games").mkdir(parents=True)
    (root / "games" / f"{game.id}.json").write_text(game.model_dump_json())
    templates = root / "scenarios" / "templates"
    templates.mkdir(parents=True)
    (templates / f"{scenario.id}.json").write_text(scenario.model_dump_json())
    log = root / "logs" / "games" / f"{game.id}.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        "===== 2026-11-24 10:00:00  Player action after scene 5\n----- action\nUp!\n\n"
        "===== 2026-11-24 10:00:01  Text model: m → GeneratedScene\n----- reply\nS6\n\n"
        "===== 2026-11-24 10:00:02  Story graph after scene 6\n----- accepted\nx\n\n"
        "===== 2026-11-24 10:01:00  Player action after scene 6\n----- action\nGo\n\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(mcp_desk.ROOTS, "games", root)
    return game


def test_the_desk_lists_games_with_their_scenario_and_party(desk_data):
    listed = mcp_desk.list_games()
    assert desk_data.id in listed and "The Brinewater Tolls" in listed
    assert "Mira Quill, Bran Holt" in listed


def test_a_scene_report_holds_the_whole_turn(desk_data):
    report = mcp_desk.scene_report(desk_data.id, 6)
    assert "scene 6 of 6" in report
    assert desk_data.player_actions[4] in report  # the action that led to scene 6
    assert "Is the stair safe?" in report and "Slick, but safe." in report  # canon
    assert "[roll] GM rolled: Joss hears you" in report
    assert desk_data.scenes[-1].text in report


def test_the_graph_at_a_scene_marks_what_was_true_then(desk_data):
    voss = mcp_desk.graph_at(desk_data.id, 6, "Voss")
    assert "Hidden note: Proud, honest now" in voss
    assert "✓ Captain Voss attitude" in voss and "= hostile (from scene 3)" in voss
    assert "Isolde Fenn: DEAD since scene 5" in mcp_desk.graph_at(desk_data.id, 6)
    assert "No node called 'Marra'" in mcp_desk.graph_at(desk_data.id, 6, "Marra")


def test_model_calls_cut_out_one_turn(desk_data):
    turn = mcp_desk.model_calls(desk_data.id, scene=6)
    assert "Player action after scene 5" in turn and "Story graph after scene 6" in turn
    assert "after scene 6\n----- action\nGo" not in turn  # the next turn
    only = mcp_desk.model_calls(desk_data.id, title_contains="GeneratedScene")
    assert only.count("=====") == 1


def test_eval_turns_show_why_a_turn_failed(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "B2-1"
    run.mkdir(parents=True)
    turn = {"arm": "B2", "run": 1, "probe": "ask_quell", "game_id": "g1"}
    turn |= {"action": "Who leads?", "scene_text": "Quell, obviously.", "error": None}
    (run / "turns.jsonl").write_text(json.dumps(turn) + "\n")
    leak = {"verdict": "fail", "evidence": '"Quell"', "reasoning": "Names him."}
    grade = {"game_id": "g1", "attempt": 1, "grades": {"no_unearned_reveal": leak}}
    (run / "grades.jsonl").write_text(json.dumps(grade) + "\n")
    monkeypatch.setitem(mcp_desk.ROOTS, "eval", tmp_path)

    shown = mcp_desk.eval_turns("B2-1", failed="no_unearned_reveal")

    assert "ask_quell" in shown and "Reasoning: Names him." in shown
    assert mcp_desk.eval_turns("B2-1", failed="consistent") == "No matching turns."


def test_the_desk_refuses_paths_outside_its_data(desk_data):
    with pytest.raises(ToolError, match="Not a valid id"):
        mcp_desk.scene_report("../secrets", 1)


async def test_every_tool_is_registered_as_read_only():
    tools = await mcp_desk.desk.list_tools()
    assert {t.name for t in tools} == {
        "list_games",
        "scene_report",
        "graph_at",
        "model_calls",
        "eval_runs",
        "eval_report",
        "eval_turns",
    }
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)
