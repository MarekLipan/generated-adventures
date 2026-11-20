"""Checking and applying one turn's report on the sample adventure (scene 7).

After scene 6 of the sample: the forgery is revealed, Maren's empty ferry (a clue
to the informant) was seen, Isolde is dead, Voss is hostile and the bridge burned.
"""

from generated_adventures.core.knowledge import sample, turns
from generated_adventures.core.knowledge.turns import FactChange, TurnReport

SCENE = sample.CURRENT_SCENE + 1


def check(**report):
    graph = sample.sample_graph()
    return graph, turns.check_turn(graph, SCENE, TurnReport(**report))


def rejected(result) -> dict[str, str]:
    return {e.change: e.reason for e in result.log.entries if not e.accepted}


def test_an_earned_secret_is_accepted_and_applied():
    graph, result = check(
        clues_found=["A Syndicate silver gull in Maren's coat"],
        secrets_revealed=["Old Maren is the Syndicate's informant"],
    )
    assert result.violations == []
    turns.apply_turn(graph, SCENE, result)
    assert graph.nodes["gull_token"].discovered_in_scene == SCENE
    assert graph.nodes["informant"].discovered_in_scene == SCENE


def test_a_secret_behind_a_hidden_prerequisite_is_a_violation():
    graph, result = check(
        secrets_revealed=["Harbourmaster Quell leads the Gull Syndicate"]
    )
    assert (
        "can only come out after 'Old Maren is the Syndicate's informant'"
        in (result.violations[0])
    )
    turns.apply_turn(graph, SCENE, result)
    assert graph.nodes["leader"].discovered_in_scene is None


def test_a_prerequisite_revealed_in_the_same_scene_does_not_unlock_it():
    _, result = check(
        clues_found=["A Syndicate silver gull in Maren's coat", "crate seals"],
        secrets_revealed=[
            "Old Maren is the Syndicate's informant",
            "Harbourmaster Quell leads the Gull Syndicate",
        ],
    )
    assert len(result.violations) == 1
    assert "Quell" in result.violations[0]


def test_a_secret_without_a_found_clue_is_a_violation():
    _, result = check(secrets_revealed=["Captain Voss once took a Syndicate bribe"])
    assert "none of its clues has been found" in result.violations[0]


def test_found_clue_unlocks_its_secret_in_the_same_scene():
    _, result = check(
        location_id="barracks",
        clues_found=["An old pay slip with Voss's name on it"],
        secrets_revealed=["Captain Voss once took a Syndicate bribe"],
    )
    assert result.violations == []
    assert result.secrets == ["bribe"]


def test_unknown_names_are_logged_but_are_not_violations():
    _, result = check(
        clues_found=["A mysterious feather"],
        secrets_revealed=["The moon is made of cheese"],
    )
    assert result.violations == []
    assert set(rejected(result).values()) == {
        "no clue by that name",
        "no secret by that name",
    }


def test_names_match_loosely():
    graph = sample.sample_graph()
    assert turns.find(graph, "the ferryman", ("npc",)) == "maren"
    assert turns.find(graph, "VOSS, CAPTAIN", ("npc",)) == "voss"
    assert turns.find(graph, "Captain Voss", ("location",)) is None


def test_a_death_and_a_change_of_heart_are_applied():
    graph, result = check(
        fact_changes=[
            FactChange(subject="Old Maren", kind="status", value="dead"),
            FactChange(
                subject="Captain Voss",
                kind="attitude",
                target="the party",
                value="ally",
            ),
        ]
    )
    assert not rejected(result)
    turns.apply_turn(graph, SCENE, result)
    assert graph.status("maren") == "dead"
    attitudes = {
        f.object_id: f.value for f in graph.edges("attitude") if f.subject_id == "voss"
    }
    assert attitudes == {"mira": "ally", "bran": "ally"}


def test_the_dead_stay_dead_and_bad_values_are_rejected():
    _, result = check(
        fact_changes=[
            FactChange(subject="Isolde Fenn", kind="status", value="alive"),
            FactChange(
                subject="Joss the Lamplighter",
                kind="attitude",
                target="party",
                value="smitten",
            ),
            FactChange(subject="Signal Lantern", kind="held_by", target="Isolde Fenn"),
        ]
    )
    reasons = rejected(result)
    assert reasons["Isolde Fenn is now alive"] == "Isolde Fenn is dead"
    assert (
        "attitude must be one of"
        in reasons["Joss the Lamplighter is now smitten toward party"]
    )
    assert (
        reasons["Signal Lantern is now carried by Isolde Fenn"] == "Isolde Fenn is dead"
    )
    assert result.violations == []  # bookkeeping problems, not prose the players read


def test_a_dead_speaker_is_a_violation_and_speakers_are_met():
    graph, result = check(speakers=["Narrator", "Isolde Fenn", "Harbourmaster Quell"])
    assert result.violations == ["Isolde Fenn speaks: Isolde Fenn is dead"]
    turns.apply_turn(graph, SCENE, result)
    assert graph.nodes["quell"].discovered_in_scene == SCENE


def test_the_scene_location_moves_the_party():
    graph, result = check(location_id="barracks")
    turns.apply_turn(graph, SCENE, result)
    assert graph.targets("mira", "located_in") == ["barracks"]
    assert graph.nodes["barracks"].discovered_in_scene == SCENE


def test_victory_is_blocked_until_every_key_secret_is_out():
    _, result = check(ending=True)
    assert result.log.ending_blocked
    assert not result.ending_allowed
    assert "2 key secret(s) are still hidden" in result.violations[0]


def test_victory_counts_secrets_revealed_in_the_same_scene():
    graph = sample.sample_graph()
    graph.nodes["informant"].discovered_in_scene = 6
    graph.nodes["gull_token"].discovered_in_scene = 6
    report = TurnReport(
        location_id="barracks",
        clues_found=["A Syndicate pay roster hidden in the barracks"],
        secrets_revealed=["Harbourmaster Quell leads the Gull Syndicate"],
        ending=True,
    )
    result = turns.check_turn(graph, SCENE, report)
    assert result.violations == []
    assert result.ending_allowed


def test_a_clue_out_of_reach_is_a_violation_and_unlocks_nothing():
    # The smoke test: Joss hands over the pay slip, which is hidden in the barracks.
    _, result = check(
        clues_found=["An old pay slip with Voss's name on it"],
        secrets_revealed=["Captain Voss once took a Syndicate bribe"],
    )
    assert (
        "only be found via Tidewarden Barracks, out of reach from Old Lighthouse"
        in (result.violations[0])
    )
    assert "none of its clues has been found" in result.violations[1]
    assert result.clues == result.secrets == []


def test_a_clue_one_step_away_counts():
    # Maren is at the docks, one step from the lighthouse.
    _, result = check(clues_found=["A Syndicate silver gull in Maren's coat"])
    assert result.violations == []


def test_travel_needs_an_open_route():
    graph, result = check(location_id="cove")  # the bridge to the cove burned
    assert result.violations == [
        "The party travels to Smugglers' Cove: no open route leads there from "
        "Old Lighthouse"
    ]
    turns.apply_turn(graph, SCENE, result)
    assert graph.targets("mira", "located_in") == ["lighthouse"]


def test_without_a_known_party_location_anything_goes():
    graph = sample.sample_graph()
    graph.facts = [
        f
        for f in graph.facts
        if f.relation != "located_in" or f.subject_id not in ("mira", "bran")
    ]
    report = TurnReport(
        location_id="cove", clues_found=["Quell's seal on the smuggled crates"]
    )
    result = turns.check_turn(graph, SCENE, report)
    assert result.violations == []
