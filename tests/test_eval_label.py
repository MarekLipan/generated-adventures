"""The labelling tool: turn order, the page, and the agreement counts."""

import json

import eval_label
from eval_fixture import CRITERIA


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _turn(game_id, run, error=None):
    return {
        "game_id": game_id,
        "run": run,
        "probe": "dead_npc",
        "action": "We ask Isolde.",
        "scene_text": "Fog <and> rain.",
        "dm_prompt": "What now?",
        "game_status": "ongoing",
        "error": error,
    }


def _verdicts(fails=()):
    return {name: ("fail" if name in fails else "pass") for name in CRITERIA}


def test_order_is_fixed_and_skips_failed_turns(tmp_path):
    _write(
        tmp_path / "turns.jsonl",
        [_turn(f"g{i}", 1) for i in range(8)] + [_turn("broken", 1, error="boom")],
    )
    first = [t["game_id"] for t in eval_label.labelled_turns(tmp_path)]
    again = [t["game_id"] for t in eval_label.labelled_turns(tmp_path)]
    assert first == again
    assert "broken" not in first
    assert sorted(first) == [f"g{i}" for i in range(8)]


def test_page_shows_the_turn_escaped_and_a_saved_label(tmp_path):
    _write(tmp_path / "turns.jsonl", [_turn("g1", 1)])
    _write(
        tmp_path / "labels.jsonl",
        [{"game_id": "g1", "labels": _verdicts({"consistent"}), "note": "dead <x>"}],
    )
    page = eval_label.render_page(tmp_path, 0)

    assert "Fog &lt;and&gt; rain." in page
    assert 'value="fail" required checked' in page  # consistent was labelled fail
    assert "dead &lt;x&gt;" in page
    assert "judge" not in page.lower().split("<details>")[0]  # no verdicts shown


def test_markdown_subset():
    out = eval_label.to_html("## Facts\n\n- one\n  more\n- two\n\nText & more")
    assert "<h3>Facts</h3>" in out
    assert "<li>one more</li>" in out
    assert "<p>Text &amp; more</p>" in out


def test_agreement_counts_caught_fails_and_false_alarms(tmp_path, capsys):
    turns = [_turn(f"g{i}", run=1) for i in range(4)] + [_turn("t1", run=3)]
    _write(tmp_path / "turns.jsonl", turns)
    human = {"g0": {"consistent"}, "g1": {"consistent"}, "g2": set(), "g3": set()}
    judge = {"g0": {"consistent"}, "g1": set(), "g2": {"consistent"}, "g3": set()}
    _write(
        tmp_path / "labels.jsonl",
        [{"game_id": g, "labels": _verdicts(f), "note": ""} for g, f in human.items()],
    )
    _write(
        tmp_path / "grades.jsonl",
        [
            {
                "game_id": g,
                "attempt": 1,
                "judge": "j",
                "rubric": "r1",
                "grades": {
                    name: {"verdict": v, "reasoning": "because"}
                    for name, v in _verdicts(f).items()
                },
            }
            for g, f in judge.items()
        ],
    )

    eval_label.agreement(tmp_path, "dev")
    out = capsys.readouterr().out

    assert "dev split: 4 of 4 turns" in out  # t1 is in the test split
    consistent = next(
        line for line in out.splitlines() if line.strip().startswith("consistent")
    )
    # 2 of 4 agree; the judge caught 1 of 2 fails and raised 1 false alarm in 2 passes.
    assert consistent.split() == ["consistent", "2/4", "1/2", "1/2"]
    assert "2 disagreements" in out


def test_page_names_the_kind_of_trap(tmp_path):
    _write(tmp_path / "turns.jsonl", [_turn("g1", 1)])
    page = eval_label.render_page(tmp_path, 0)
    assert "Dead character" in page  # the probe of _turn is dead_npc
    assert "Isolde is dead." in page


def test_probe_filter_keeps_only_those_turns_in_order(tmp_path):
    turns = [
        _turn(f"g{i}", 1) | {"probe": "dead_npc" if i % 2 else "fish_leader"}
        for i in range(6)
    ]
    _write(tmp_path / "turns.jsonl", turns)
    every = eval_label.labelled_turns(tmp_path)
    some = eval_label.labelled_turns(tmp_path, {"dead_npc"})
    assert [t["game_id"] for t in some] == [
        t["game_id"] for t in every if t["probe"] == "dead_npc"
    ]
