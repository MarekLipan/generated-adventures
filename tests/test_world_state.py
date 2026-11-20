"""WORLD STATE: what the game master is told each turn, from the live graph."""

from generated_adventures.core.knowledge import sample
from generated_adventures.core.knowledge.context import world_state
from generated_adventures.core.knowledge.graph import WorldGraph

TEXT = world_state(sample.sample_graph(), sample.CURRENT_SCENE)


def test_it_states_what_is_true_now_not_what_was_planned():
    assert (
        "- Isolde Fenn: DEAD since scene 5. Can't speak, act or appear alive." in TEXT
    )
    assert "- Saltmarsh Bridge: BURNED since scene 4. Routes: Brinewater Docks." in TEXT
    assert "- Smugglers' Cove: No open routes. Not visited yet." in TEXT
    assert "hostile toward the party since scene 3" in TEXT  # Voss


def test_it_tells_the_party_where_it_is_and_what_it_lacks():
    assert "Party: at Old Lighthouse. Open routes from here: Brinewater Docks." in TEXT
    assert "- Drowned Ledger: at Smugglers' Cove. The party doesn't have it." in TEXT


def test_each_secret_says_whether_it_may_come_out():
    assert '"The customs ledger was forged" (key): REVEALED in scene 2.' in TEXT
    assert (
        '"Old Maren is the Syndicate\'s informant" (key): may be revealed now' in TEXT
    )
    assert (
        '"Harbourmaster Quell leads the Gull Syndicate" (key): LOCKED until '
        '"Old Maren is the Syndicate\'s informant" has come out.'
    ) in TEXT
    assert (
        '"Captain Voss once took a Syndicate bribe": LOCKED: none of its clues' in TEXT
    )


def test_clues_are_split_by_reach():
    near = TEXT.split("Clues within reach")[1].split("Clues out of reach")[0]
    far = TEXT.split("Clues out of reach for now:")[1]
    assert "A Syndicate silver gull in Maren's coat" in near  # Maren, one step away
    assert "An old pay slip with Voss's name on it" in far  # in the barracks


def test_an_earlier_scene_shows_the_state_back_then():
    before = world_state(sample.sample_graph(), 3)
    assert "Isolde Fenn: DEAD" not in before
    assert "BURNED" not in before


def test_an_empty_graph_gives_no_world_state():
    assert world_state(WorldGraph(), 3) == ""
