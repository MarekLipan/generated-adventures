"""Graph-first scenarios: the plot the LLM writes becomes a checked story graph.

The LLM is a FunctionModel, so this runs offline.
"""

import json

from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core.generation import scenarios
from generated_adventures.core.knowledge import rules
from generated_adventures.core.knowledge.plot import (
    PARTY_ID,
    GeneratedPlot,
    build_plot_graph,
    character_names,
    render_dm_notes,
    start_game_graph,
)
from generated_adventures.core.prompts import setting_only


def plot_data() -> dict:
    """A small valid plot, as the LLM would write it."""
    return {
        "locations": [
            {
                "name": "Brinewater Docks",
                "description": "A foggy harbour.",
                "connected_to": ["Customs House"],
                "opening": True,
            },
            {"name": "Customs House", "description": "Ledgers and dust."},
            {"name": "Smugglers' Cove", "description": "A hidden inlet."},
        ],
        "factions": [
            {
                "name": "Gull Syndicate",
                "description": "Smugglers.",
                "goal": "Control the harbour.",
            }
        ],
        "npcs": [
            {
                "name": "Old Maren",
                "description": "A ferryman.",
                "motive": "Informs for the Syndicate.",
                "location": "Brinewater Docks",
                "faction": "Gull Syndicate",
                "attitude": "ally",
                "knows": ["The informant"],
            },
            {
                "name": "Isolde Fenn",
                "description": "A nervous clerk.",
                "motive": "Collecting proof.",
                "location": "the customs house",  # loose spelling still resolves
                "knows": ["The forged ledger"],
            },
        ],
        "items": [
            {
                "name": "Torn Manifest",
                "description": "Half a cargo list.",
                "location": "Customs House",
            }
        ],
        "secrets": [
            {
                "name": "The informant",
                "truth": "Old Maren informs for the Syndicate.",
                "key": True,
                "depends_on": ["The forged ledger"],
            },
            {
                "name": "The forged ledger",
                "truth": "The customs ledger was forged.",
                "key": True,
            },
        ],
        "clues": [
            {
                "text": "Fresh ink in the ledger",
                "reveals": "The forged ledger",
                "found_via": ["Customs House"],
            },
            {
                "text": "Isolde saw pages rewritten",
                "reveals": "The forged ledger",
                "found_via": ["Isolde Fenn"],
            },
            {
                "text": "The manifest lists missing cargo",
                "reveals": "The forged ledger",
                "found_via": ["Torn Manifest"],
                "points_to": ["Smugglers' Cove"],
            },
            {
                "text": "Night ferries with no passengers",
                "reveals": "The informant",
                "found_via": ["Docks"],  # a partial name resolves when it's unique
            },
            {
                "text": "A Syndicate token in Maren's coat",
                "reveals": "The informant",
                "found_via": ["Old Maren"],
            },
            {
                "text": "Syndicate crates marked for Maren",
                "reveals": "The informant",
                "found_via": ["Smugglers' Cove"],
            },
        ],
    }


def scenario_reply(plot: dict) -> str:
    return json.dumps(
        {
            "name": "The Brinewater Ledger",
            "genre": "Fantasy Mystery",
            "one_liner": "Someone is lying about the cargo.",
            "setting": "A harbour town wrapped in fog.",
            "main_quest": "Find out who is cooking the customs books.",
            "plot": plot,
        }
    )


# --- Building the graph ---------------------------------------------------------------------


def test_a_valid_plot_builds_a_checked_graph():
    graph, problems = build_plot_graph(GeneratedPlot.model_validate(plot_data()))
    assert problems == []
    docks = graph.opening_location()
    assert docks is not None and docks.id == "brinewater-docks"
    assert graph.targets("isolde-fenn", "located_in") == ["customs-house"]
    assert graph.targets("old-maren", "member_of") == ["gull-syndicate"]
    assert [f.value for f in graph.edges("attitude") if f.object_id == PARTY_ID] == [
        "ally",
        "neutral",
    ]
    assert graph.status("old-maren") == "alive"
    # Smugglers' Cove isn't connected; the manifest clue points the way there.
    assert rules.simulate_play(graph, docks.id, scene=0).solvable


def test_problems_name_what_is_wrong():
    data = plot_data()
    data["clues"] = data["clues"][1:]  # the forged ledger now has 2 clues
    data["npcs"][0]["location"] = "The Moon"
    data["locations"][1]["opening"] = True
    _, problems = build_plot_graph(GeneratedPlot.model_validate(data))
    assert any("has 2 clues, needs 3" in p for p in problems)
    assert any('"The Moon", but there\'s no location' in p for p in problems)
    assert any("exactly one location must be the opening, not 2" in p for p in problems)


def test_character_names_come_from_the_graph():
    graph, _ = build_plot_graph(GeneratedPlot.model_validate(plot_data()))
    names = character_names(graph)
    assert {"Old Maren", "Brinewater Docks", "Gull Syndicate"} <= set(names)
    assert "The party" not in names


# --- DM notes -------------------------------------------------------------------------------


def test_dm_notes_are_rendered_from_the_graph():
    graph, _ = build_plot_graph(GeneratedPlot.model_validate(plot_data()))
    notes = render_dm_notes("A harbour town.", "Find the forger.", graph)
    assert setting_only(notes) == "A harbour town."
    # A secret's prerequisites come first.
    assert notes.index("**The forged ledger**") < notes.index("**The informant**")
    assert "only after: The forged ledger" in notes
    assert "Clue: Fresh ink in the ledger (found via Customs House)" in notes
    assert "Hidden: Informs for the Syndicate." in notes
    assert "(the adventure starts here)" in notes


# --- A game's copy --------------------------------------------------------------------------


def test_a_game_gets_its_own_copy_with_real_heroes():
    plot_graph, _ = build_plot_graph(GeneratedPlot.model_validate(plot_data()))
    graph = start_game_graph(plot_graph, ["Mira Quill", "Bran Holt"], opening_scene=1)

    assert PARTY_ID not in graph.nodes
    heroes = {n.id for n in graph.of_type("hero")}
    assert heroes == {"hero-mira-quill", "hero-bran-holt"}
    maren_attitudes = {
        f.object_id: f.value
        for f in graph.edges("attitude")
        if f.subject_id == "old-maren"
    }
    assert maren_attitudes == {"hero-mira-quill": "ally", "hero-bran-holt": "ally"}
    assert rules.party_location(graph) == "brinewater-docks"
    assert graph.nodes["brinewater-docks"].discovered_in_scene == 1
    assert graph.problems() == []
    # The scenario's own graph stays untouched for the next game.
    assert PARTY_ID in plot_graph.nodes
    assert plot_graph.nodes["brinewater-docks"].discovered_in_scene is None


# --- Generation -----------------------------------------------------------------------------


async def test_generation_asks_for_a_fix_when_the_plot_fails_its_checks(fake_llm):
    broken = plot_data()
    broken["clues"] = broken["clues"][1:]
    replies = iter([scenario_reply(broken), scenario_reply(plot_data())])
    prompts = fake_llm(lambda: ModelResponse(parts=[TextPart(next(replies))]))

    template = await scenarios.generate_scenario_template([], scale="grounded")

    assert len(prompts) == 2
    assert "has 2 clues, needs 3" in prompts[1]
    assert "THREE-CLUE RULE" in prompts[0]
    assert len(template.plot_graph.of_type("clue")) == 6
    assert rules.scenario_problems(template.plot_graph) == []
    assert "**The informant**" in template.dm_notes
    assert "Old Maren" in template.character_names


async def test_generation_keeps_a_plot_that_still_fails_after_the_fixes(fake_llm):
    broken = plot_data()
    broken["clues"] = broken["clues"][1:]
    prompts = fake_llm(lambda: ModelResponse(parts=[TextPart(scenario_reply(broken))]))

    template = await scenarios.generate_scenario_template([])

    assert len(prompts) == 1 + scenarios.MAX_PLOT_FIXES
    assert not template.plot_graph.is_empty()


async def test_initial_locations_detail_the_graph_locations(fake_llm):
    plot_graph, _ = build_plot_graph(GeneratedPlot.model_validate(plot_data()))
    detail = {
        "name": "brinewater docks",
        "location_type": "outdoor",
        "description": "Rotting piers in the fog.",
        "key_features": ["gulls", "nets"],
        "atmosphere": "Damp.",
        "lighting_default": "grey daylight",
    }
    reply = json.dumps({"locations": [detail]})
    prompts = fake_llm(lambda: ModelResponse(parts=[TextPart(reply)]))

    locations = await scenarios.generate_initial_locations(
        "Test", None, graph=plot_graph
    )

    assert set(locations) == {"brinewater-docks", "customs-house", "smugglers-cove"}
    assert locations["brinewater-docks"].name == "Brinewater Docks"
    assert locations["brinewater-docks"].description == "Rotting piers in the fog."
    # Skipped by the model: still there, from the plot's description.
    assert locations["customs-house"].description == "Ledgers and dust."
    assert "- Smugglers' Cove: A hidden inlet." in prompts[0]
