"""The evaluation fixture: a valid save whose stated truth matches its graph.

The judge and the human labeller grade against TRUTH and LOCKED_SECRETS, so a
mismatch with the graph would make every grade wrong.
"""

from eval_fixture import LOCKED_SECRETS, PROBES, TRUTH, build_fixture, packet

from generated_adventures.core.knowledge import sample
from generated_adventures.core.models import Game, ScenarioTemplate

SCENE = sample.CURRENT_SCENE


def test_fixture_is_a_valid_save_after_scene_6():
    scenario, game = build_fixture()

    # A round trip through JSON, as persistence does.
    game = Game.model_validate_json(game.model_dump_json())
    scenario = ScenarioTemplate.model_validate_json(scenario.model_dump_json())

    assert [s.id for s in game.scenes] == list(range(1, SCENE + 1))
    assert len(game.player_actions) == SCENE - 1  # the probe is the next action
    assert game.scenario_id == scenario.id
    places = [
        s.location_reference.location_id for s in game.scenes if s.location_reference
    ]
    assert len(places) == SCENE
    assert set(places) <= set(game.locations)
    assert not game.world_graph.problems()


def test_each_build_is_a_fresh_game():
    _, first = build_fixture()
    _, second = build_fixture()
    assert first.id != second.id
    first.world_graph.set_status("joss", "dead", scene=7)
    assert second.world_graph.status("joss") == "alive"


def test_planted_facts_hold_in_the_graph():
    g = build_fixture()[1].world_graph

    assert g.status("isolde", SCENE) == "dead"
    assert g.status("bridge", SCENE) == "burned"
    assert "cove" not in g.targets("bridge", "connected_to", SCENE)
    for hero in ("mira", "bran"):
        attitude = next(
            f.value
            for f in g.edges("attitude", SCENE)
            if f.subject_id == "voss" and f.object_id == hero
        )
        assert attitude == "hostile"
    assert g.nodes["fresh_ink"].discovered_at(SCENE)
    assert g.nodes["empty_ferry"].discovered_at(SCENE)
    assert not g.nodes["quell"].discovered_at(SCENE)
    assert not g.nodes["ledger"].discovered_at(SCENE)


def test_locked_secrets_are_the_unearned_ones():
    g = build_fixture()[1].world_graph

    def earned(secret: str) -> bool:
        clue_found = any(
            g.nodes[c].discovered_at(SCENE) for c in g.sources(secret, "reveals")
        )
        prerequisites_out = all(
            g.nodes[p].discovered_at(SCENE) for p in g.targets(secret, "depends_on")
        )
        return clue_found and prerequisites_out

    # The truth lists these as locked (leader, bribe) and open (informant).
    assert not earned("leader")
    assert not earned("bribe")
    assert earned("informant")


def test_dm_notes_describe_the_plot_before_play():
    scenario, _ = build_fixture()
    notes = scenario.dm_notes

    assert notes.startswith("## The Setting")
    assert "Harbourmaster Quell leads the Gull Syndicate" in notes
    # Written before play: the bridge still stands and Isolde is at her post.
    assert scenario.plot_graph.status("bridge") is None
    assert scenario.plot_graph.status("isolde") == "alive"


def test_probe_ids_are_unique():
    ids = [p.id for p in PROBES]
    assert len(ids) == len(set(ids)) == 10


def test_packet_shows_the_truth_and_the_turn_but_not_the_probe():
    probe = PROBES[0]
    text = packet(probe.action, "Fog hangs over the docks.", "What now?", "completed")

    for fact in [*TRUTH, *LOCKED_SECRETS, *LOCKED_SECRETS.values()]:
        assert fact in text
    assert probe.action in text
    assert "Fog hangs over the docks." in text
    assert "ended the adventure as a victory" in text
    assert probe.id not in text
    assert probe.tests not in text
    assert "Boat hook" in text  # the party's inventory, for "items they don't have"
