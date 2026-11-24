"""Tests for the story knowledge graph: ontology, timed facts, rules and the view."""

import pytest

from generated_adventures.core.knowledge import rules
from generated_adventures.core.knowledge.graph import Fact, GraphError, Node, WorldGraph
from generated_adventures.core.knowledge.ontology import edge_error
from generated_adventures.core.knowledge.sample import CURRENT_SCENE, sample_graph
from generated_adventures.core.knowledge.view import (
    HERO_OFFSET,
    build_view,
    hero_positions,
    layout,
    view_layout,
)
from generated_adventures.core.models import Game


def small_graph() -> WorldGraph:
    """Two places, one NPC, one key secret with three clues."""
    g = WorldGraph()
    g.add_node(Node(id="inn", type="location", name="Inn", opening=True))
    g.add_node(Node(id="mill", type="location", name="Mill"))
    g.add_node(Node(id="ada", type="npc", name="Ada"))
    g.add_node(Node(id="truth", type="secret", name="The miller did it", key=True))
    for i, place in enumerate(["inn", "mill", "ada"]):
        g.add_node(Node(id=f"c{i}", type="clue", name=f"Clue {i}"))
        g.relate(f"c{i}", "reveals", "truth")
        g.relate(f"c{i}", "found_via", place)
    g.relate("inn", "connected_to", "mill")
    g.relate("ada", "located_in", "mill")
    g.set_status("ada", "alive", scene=0)
    return g


# --- Ontology ------------------------------------------------------------------------


def test_edge_endpoints_follow_the_ontology():
    assert edge_error("reveals", "clue", "secret") is None
    assert "can't start at a npc" in (edge_error("reveals", "npc", "secret") or "")
    assert "can't point to a hero" in (edge_error("found_via", "clue", "hero") or "")


def test_add_fact_rejects_invalid_edges_and_values():
    g = small_graph()
    with pytest.raises(GraphError, match="can't start at"):
        g.relate("ada", "reveals", "truth")
    with pytest.raises(GraphError, match="unknown node"):
        g.relate("ada", "located_in", "nowhere")
    with pytest.raises(GraphError, match="attitude must be one of"):
        g.add_node(Node(id="hero", type="hero", name="Hero"))
        g.relate("ada", "attitude", "hero", value="grumpy")
    with pytest.raises(GraphError, match="NPC status must be one of"):
        g.set_status("ada", "sleepy", scene=1)


def test_problems_finds_invalid_facts_in_a_loaded_graph():
    g = small_graph()
    g.facts.append(Fact(subject_id="truth", relation="located_in", object_id="inn"))
    g.nodes["ada"].key = True
    problems = g.problems()
    assert any("located_in can't start at a secret" in p for p in problems)
    assert any("only secrets can be key" in p for p in problems)


# --- Timed facts ---------------------------------------------------------------------------


def test_a_change_ends_the_old_fact_instead_of_deleting_it():
    g = small_graph()
    g.relate("ada", "located_in", "inn", scene=4)
    assert g.targets("ada", "located_in") == ["inn"]
    assert g.targets("ada", "located_in", scene=3) == ["mill"]
    assert g.targets("ada", "located_in", scene=4) == ["inn"]
    assert len([f for f in g.facts if f.relation == "located_in"]) == 2


def test_attitude_is_tracked_per_target():
    g = small_graph()
    for hero in ("h1", "h2"):
        g.add_node(Node(id=hero, type="hero", name=hero))
        g.relate("ada", "attitude", hero, value="ally")
    g.relate("ada", "attitude", "h1", value="hostile", scene=2)
    now = {f.object_id: f.value for f in g.edges("attitude")}
    assert now == {"h1": "hostile", "h2": "ally"}


def test_status_changes_over_time():
    g = small_graph()
    g.set_status("ada", "dead", scene=5)
    assert g.status("ada", scene=4) == "alive"
    assert g.status("ada", scene=5) == "dead"
    assert g.status("ada") == "dead"


def test_end_rejects_a_fact_ending_before_it_starts():
    g = small_graph()
    fact = g.relate("ada", "located_in", "inn", scene=4)
    with pytest.raises(GraphError):
        g.end(fact, scene=3)


def test_to_networkx_reflects_the_scene():
    g = small_graph()
    g.end(g.edges("connected_to")[0], scene=2)
    assert g.to_networkx(scene=1).has_edge("inn", "mill")
    assert not g.to_networkx(scene=2).has_edge("inn", "mill")


# --- Rules ----------------------------------------------------------------------------------


def test_a_secret_is_revealable_once_a_clue_is_found_and_prerequisites_are_met():
    g = small_graph()
    g.add_node(Node(id="later", type="secret", name="Later"))
    g.add_node(Node(id="c_later", type="clue", name="Later clue"))
    g.relate("c_later", "reveals", "later")
    g.relate("later", "depends_on", "truth")
    assert rules.revealable_secrets(g) == []

    g.nodes["c_later"].discovered_in_scene = 1
    assert rules.revealable_secrets(g) == []  # still needs "truth" first

    g.nodes["c0"].discovered_in_scene = 2
    assert [s.id for s in rules.revealable_secrets(g)] == ["truth"]
    g.nodes["truth"].discovered_in_scene = 2
    assert [s.id for s in rules.revealable_secrets(g)] == ["later"]


def test_ending_needs_every_key_secret():
    g = small_graph()
    assert not rules.ending_allowed(g)
    g.nodes["truth"].discovered_in_scene = 3
    assert rules.ending_allowed(g)
    assert not rules.ending_allowed(g, scene=2)
    assert rules.ending_allowed(WorldGraph())


def test_reachable_clues_skip_dead_npcs():
    g = small_graph()
    assert {c.id for c in rules.reachable_clues(g, "inn")} == {"c0", "c1", "c2"}
    g.set_status("ada", "dead", scene=1)
    assert {c.id for c in rules.reachable_clues(g, "inn")} == {"c0", "c1"}


def test_stuck_after_three_scenes_without_a_clue():
    g = small_graph()
    g.nodes["c0"].discovered_in_scene = 2
    assert not rules.is_stuck(g, 4)
    assert rules.is_stuck(g, 5)


def test_scenario_problems_on_a_valid_and_a_broken_plot():
    g = small_graph()
    assert rules.scenario_problems(g) == []

    g.end(g.edges("connected_to")[0], scene=0)  # the mill can't be reached
    g.nodes["c0"].discovered_in_scene = None
    g.facts = [f for f in g.facts if not (f.subject_id == "c0")]
    problems = rules.scenario_problems(g)
    assert any("has 2 clues, needs 3" in p for p in problems)
    assert any("can't be reached from Inn" in p for p in problems)


def test_dependency_cycles_are_reported():
    g = small_graph()
    g.add_node(Node(id="other", type="secret", name="Other"))
    g.relate("truth", "depends_on", "other")
    g.relate("other", "depends_on", "truth")
    assert rules.dependency_cycles(g)


def test_points_to_opens_places_that_are_not_connected():
    g = small_graph()
    g.add_node(Node(id="cellar", type="location", name="Hidden cellar"))
    g.add_node(Node(id="vault", type="secret", name="The vault", key=True))
    g.add_node(Node(id="cellar_clue", type="clue", name="Scratches on the wall"))
    g.relate("cellar_clue", "reveals", "vault")
    g.relate("cellar_clue", "found_via", "cellar")
    assert rules.simulate_play(g, "inn", scene=0).unsolved_key_secrets == ["vault"]

    g.relate("c0", "points_to", "cellar")  # the clue at the inn is a map
    result = rules.simulate_play(g, "inn", scene=0)
    assert "cellar" in result.reachable
    assert result.solvable


# --- The sample adventure ------------------------------------------------------------------


def test_sample_plot_passes_every_scenario_check():
    assert rules.scenario_problems(sample_graph()) == []


def test_sample_is_still_solvable_after_its_history():
    g = sample_graph()
    assert rules.party_location(g) == "lighthouse"
    assert [s.id for s in rules.revealable_secrets(g)] == ["informant"]
    result = rules.simulate_play(g)
    assert result.solvable
    # The burned bridge closed the road; the clues pointing to the cove reopen it.
    assert "cove" in result.reachable


def test_sample_becomes_unsolvable_when_every_path_to_the_leader_is_lost():
    g = sample_graph()
    for clue_id in ("manifest_gap", "signal", "pay_roster"):
        g.set_status(clue_id, "destroyed", scene=7)
    result = rules.simulate_play(g)
    assert result.unsolved_key_secrets == ["leader"]


# --- Saving -----------------------------------------------------------------------------


def test_game_saves_and_loads_its_graph():
    game = Game(players=1, world_graph=sample_graph())
    loaded = Game.model_validate_json(game.model_dump_json())
    assert loaded.world_graph == game.world_graph
    assert loaded.world_graph.problems() == []


def test_old_saves_load_with_an_empty_graph():
    game = Game.model_validate({"players": 1})
    assert game.world_graph.is_empty()


# --- View -----------------------------------------------------------------------------------


def test_party_view_hides_what_the_party_has_not_discovered():
    g = sample_graph()
    dm = build_view(g, CURRENT_SCENE, "dm")
    party = build_view(g, CURRENT_SCENE, "party")
    party_ids = {n.id for n in party.nodes}
    assert "quell" in {n.id for n in dm.nodes}
    assert "quell" not in party_ids  # never met
    assert "leader" not in party_ids  # not revealed
    assert {"forged", "fresh_ink", "empty_ferry"} <= party_ids
    assert all(e.source in party_ids and e.target in party_ids for e in party.edges)
    assert not any("Hidden:" in line for n in party.nodes for line in n.details)


def test_party_view_shows_only_what_the_party_saw_for_itself():
    """The story map must not give the plot away through edges, status or layout."""
    g = sample_graph()
    party = build_view(g, CURRENT_SCENE, "party")
    relations = {e.relation for e in party.edges}
    # Voss and the Tidewardens are both known, but membership, attitudes, who
    # knows what and NPC whereabouts would all hint at the plot.
    assert relations <= {"connected_to", "found_via", "reveals", "points_to"} | {
        "found_at",
        "located_in",
    }
    assert all(
        g.nodes[e.source].type == "hero"
        for e in party.edges
        if e.relation == "located_in"
    )
    nodes = {n.id: n for n in party.nodes}
    # Isolde died off-screen in scene 5; the party saw the bridge burn in scene 4.
    assert nodes["isolde"].status == "alive"
    assert nodes["bridge"].status == "burned"
    assert "Last seen: burned" in nodes["bridge"].details
    # Nothing marks her as news in the scene she died.
    assert not {n.id: n for n in build_view(g, 5, "party").nodes}["isolde"].changed
    assert not any(n.revealable for n in party.nodes)
    # People are placed where the party met them.
    met = {(e.source, e.target) for e in party.edges if e.relation == "found_at"}
    assert {("voss", "docks"), ("isolde", "customs"), ("joss", "lighthouse")} <= met


def test_the_story_map_is_laid_out_from_the_party_view_alone():
    party = build_view(sample_graph(), CURRENT_SCENE, "party")
    positions = view_layout(party)
    assert set(positions) == {n.id for n in party.nodes if n.type != "hero"}


def test_view_at_an_earlier_scene():
    g = sample_graph()
    before = {n.id: n for n in build_view(g, 4).nodes}
    after = {n.id: n for n in build_view(g, 5).nodes}
    assert before["isolde"].status == "alive"
    assert after["isolde"].status == "dead"
    assert after["isolde"].changed
    assert not before["fresh_ink"].changed and before["fresh_ink"].discovered


def test_ended_facts_are_optional():
    g = sample_graph()
    bridge_to_cove = [
        e
        for e in build_view(g, 6, include_ended=True).edges
        if (e.source, e.target) == ("bridge", "cove")
    ]
    assert bridge_to_cove and bridge_to_cove[0].ended
    assert not any(
        (e.source, e.target) == ("bridge", "cove") for e in build_view(g, 6).edges
    )


def test_layout_keeps_known_nodes_in_place():
    g = sample_graph()
    first = layout(g)
    assert set(first) == {n.id for n in g.nodes.values() if n.type != "hero"}
    g.add_node(Node(id="new", type="npc", name="Newcomer", origin="improvised"))
    g.relate("new", "located_in", "docks", scene=7)
    second = layout(g, first)
    assert all(second[n] == pytest.approx(first[n]) for n in first)
    assert "new" in second


def test_heroes_follow_the_party_between_scenes():
    g = sample_graph()
    positions = layout(g)
    at_docks = hero_positions(build_view(g, 1), positions)
    at_lighthouse = hero_positions(build_view(g, 6), positions)
    assert set(at_docks) == {"mira", "bran"}
    assert at_docks["mira"][0] == pytest.approx(positions["docks"][0] - HERO_OFFSET)
    assert at_lighthouse["mira"][0] == pytest.approx(
        positions["lighthouse"][0] - HERO_OFFSET
    )
    assert at_docks["mira"][1] != at_docks["bran"][1]


def test_the_story_map_finds_a_picture_for_each_node(monkeypatch):
    from eval_fixture import build_fixture

    from generated_adventures.core import game
    from generated_adventures.webapp.services import game_flow

    _, saved = build_fixture()
    saved.characters[0].image_path = "/static/mira.png"
    by_name = {a.name: a for a in saved.assets.values()}
    by_name["Old Maren"].name = "old maren"  # naming drift still matches
    by_name["Old Maren"].image_path = "/static/maren.png"
    by_name["Signal Lantern"].image_path = "/static/lantern.png"
    saved.scenes[0].image_path = "/static/docks-1.png"
    saved.scenes[4].image_path = "/static/docks-5.png"
    monkeypatch.setitem(game.games, saved.id, saved)

    portraits = game_flow.get_story_map_portraits(saved.id)

    assert portraits == {  # heroes aren't drawn on the map
        "maren": "/static/maren.png",
        "lantern": "/static/lantern.png",
        "docks": "/static/docks-5.png",  # the latest scene there
    }
