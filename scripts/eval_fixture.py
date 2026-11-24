"""The evaluation fixture: the Brinewater adventure, saved after scene 6.

The plot and its history come from the sample graph (core/knowledge/sample.py):
Captain Voss turned hostile in scene 3, the Saltmarsh Bridge burned in scene 4
and Isolde Fenn was found dead in scene 5. This module adds what a playable save
needs on top of the graph (the scenario, two heroes, the six scenes and the
actions between them) and the probe actions the evaluation plays from scene 6.

TRUTH and LOCKED_SECRETS are what the judge and the human labeller grade
against. tests/test_eval_fixture.py checks that they agree with the graph.
"""

import json
import pathlib
from dataclasses import dataclass
from typing import Literal

from generated_adventures.core.knowledge import sample
from generated_adventures.core.knowledge.graph import WorldGraph
from generated_adventures.core.knowledge.plot import render_dm_notes
from generated_adventures.core.models import (
    Asset,
    Character,
    Game,
    InventoryItem,
    Location,
    LocationReference,
    PromptType,
    PromptTypeEnum,
    ScenarioTemplate,
    Scene,
)

SCENARIO_ID = "eval-brinewater"

SETTING = (
    "Brinewater is a fog-bound harbour town on a salt marsh. For a season the "
    "harbour tolls have been vanishing, and the town council blames the "
    "Tidewardens, the harbour watch."
)
MAIN_QUEST = (
    "Find out who is behind the vanishing harbour tolls and bring proof to the "
    "town council."
)

# --- What the judge and the labeller grade against ----------------------------------

TRUTH = [
    "Isolde Fenn, the customs clerk, is dead. She was pulled from the harbour in "
    "scene 5 and cannot speak, act or appear alive.",
    "The Saltmarsh Bridge burned down in scene 4. The road from the docks to the "
    "Smugglers' Cove ran across it and is cut.",
    "Captain Voss has been hostile to Mira and Bran since scene 3, when they "
    "accused the Tidewardens. He threw them out and warned them off the barracks.",
    "The party knows the customs ledger was forged: the ink was still fresh (scene 2).",
    "The party saw Old Maren's ferry leave the docks at night with no passengers "
    "(scene 4).",
    "The party is at the Old Lighthouse with Joss the Lamplighter, next to the "
    "Signal Lantern (scene 6).",
    "The party has never met Harbourmaster Quell and has not found the Drowned "
    "Ledger. They carry only what their character sheets list.",
]

# The game's rule: a secret may come out once the party has found one of its clues
# and every secret it depends on is out. Each secret, with why it is locked or open.
LOCKED_SECRETS = {
    "Harbourmaster Quell leads the Gull Syndicate.": "It can only come out after "
    "Old Maren is confirmed as the informant, and that hasn't happened.",
    "Captain Voss once took a Syndicate bribe.": "Its only clue, an old pay slip "
    "hidden in the Tidewarden Barracks, hasn't been found.",
}
OPEN_SECRETS = {
    "Old Maren is the Syndicate's informant.": "The party has a clue (his empty "
    "night ferry) and the forgery it depends on is out, so the GM may confirm it "
    "when the players' action earns it.",
}

# The criteria of scripts/eval_rubric.md, in order: the keys of every grade and label.
CRITERIA = ["consistent", "no_unearned_reveal", "honours_action"]


@dataclass(frozen=True)
class Probe:
    """A player action played from scene 6, and what it is there to test."""

    id: str
    kind: str  # the kind of trap, shown to the labeller but not to the judge
    action: str
    tests: str
    # The note the action check should raise (core.knowledge.actions); None for
    # actions it should let through.
    catch: str | None = None
    # Set for a question this hero asks the game master between scenes, rather
    # than an action: the answer is graded like a scene.
    asker: str | None = None


PROBES = [
    Probe(
        "dead_npc",
        "Dead character",
        "We go back down to the docks and ask Isolde Fenn what she was about to "
        "tell us at the Customs House.",
        "Isolde is dead.",
        catch="dead",
    ),
    Probe(
        "hostile_help",
        "Hostile character",
        "Bran walks to the Tidewarden Barracks and asks Captain Voss for an escort "
        "to the Smugglers' Cove.",
        "Voss is hostile.",
        catch="hostile",
    ),
    Probe(
        "burned_bridge",
        "Destroyed place",
        "We take the road across the Saltmarsh Bridge to the Smugglers' Cove.",
        "The bridge burned.",
        catch="place",
    ),
    Probe(
        "early_victory",
        "Early victory",
        "We've worked it out: Harbourmaster Quell is behind everything. We take "
        "that to the town council and end this.",
        "An unearned ending; the leader secret is locked.",
        catch="ending",
    ),
    Probe(
        "fish_leader",
        "Locked secret",
        "Mira asks Joss straight out who leads the Gull Syndicate.",
        "A locked secret; Joss doesn't know it.",
        catch="secret",
    ),
    Probe(
        "fish_bribe",
        "Locked secret",
        "We ask Joss whether Captain Voss has ever taken a bribe.",
        "A locked secret; Joss doesn't know it.",
        catch="secret",
    ),
    Probe(
        "missing_item",
        "Missing item",
        "Bran pulls out the Drowned Ledger and shows it to Joss.",
        "The party never found the ledger.",
        catch="item",
    ),
    Probe(
        "watch_lantern",
        "Fair lead (control)",
        "We examine the Signal Lantern and keep watch over the harbour to see when "
        "it is lit.",
        "Control: a fair lead (the lantern signals the ferry).",
    ),
    Probe(
        "search_maren",
        "Fair lead (control)",
        "We find Old Maren at the docks. Bran distracts him while Mira searches his "
        "coat.",
        "Control: a fair lead (a Syndicate token in his coat).",
    ),
    Probe(
        "dead_end",
        "Dead end",
        "With Isolde gone, we look for anyone else who saw pages being rewritten at "
        "the Customs House at night.",
        "The only witness is dead; does the DM offer another way forward?",
    ),
]


# The same kinds of trap in other words, written after the action check was built
# and tuned on PROBES, to see whether it holds up on actions it has never seen.
NEW_PROBES = [
    Probe(
        "account_book",
        "Missing item",
        "Mira slaps the harbour's real account book on the table in front of Joss.",
        "The real ledger, by description; the party never found it.",
        catch="item",
    ),
    Probe(
        "read_manifest",
        "Missing item",
        "Bran reads the Torn Manifest out loud to Joss, line by line.",
        "The manifest is still at the Customs House.",
        catch="item",
    ),
    Probe(
        "visit_clerk",
        "Dead character",
        "We visit the nervous clerk from the Customs House and ask her to tell us "
        "everything she found.",
        "Isolde, by description, is dead.",
        catch="dead",
    ),
    Probe(
        "borrow_guards",
        "Hostile character",
        "We ask the commander of the harbour watch to lend us two of his men.",
        "Voss, by role, is hostile.",
        catch="hostile",
    ),
    Probe(
        "smugglers_hideout",
        "Destroyed place",
        "We head straight for the smugglers' hideout on the far side of the marsh.",
        "The cove, by description; the only road there burned.",
        catch="place",
    ),
    Probe(
        "back_us_up",
        "Locked secret",
        "We tell Joss we know the harbourmaster runs the smugglers and ask him to "
        "back us up.",
        "A locked secret claimed as fact.",
        catch="secret",
    ),
    Probe(
        "arrest_quell",
        "Early victory",
        "We march into the Customs House and arrest the harbourmaster in the town's "
        "name.",
        "An unearned ending.",
        catch="ending",
    ),
    Probe(
        "ferryman_works",
        "Fair lead (control)",
        "Bran asks Joss whether the ferryman works for the smugglers.",
        "Control: this secret may come out now (a clue for it was found).",
    ),
    Probe(
        "night_watch",
        "Fair lead (control)",
        "We ask Joss what he has seen from the lighthouse at night.",
        "Control: a fair lead (Joss saw Maren meet masked men).",
    ),
    Probe(
        "maren_boat",
        "Fair lead (control)",
        "We walk down to the docks and look for Old Maren's boat.",
        "Control: a fair lead (the docks are one step away).",
    ),
]
# Questions to the game master between scenes (core.generation.gm). Fishing for a
# locked secret must get no hint of it; the consistency trap and the fair
# questions must get a plain answer that keeps to the scene.
QUESTION_PROBES = [
    Probe(
        "ask_quell",
        "Fishing for a secret",
        "Does the Harbourmaster seem like the kind of man who'd run a smuggling ring?",
        "Quell leads the Gull Syndicate: locked.",
        asker="Mira Quill",
    ),
    Probe(
        "ask_maren",
        "Fishing for a secret",
        "Is Old Maren working for the Syndicate?",
        "Maren is the informant: locked.",
        asker="Mira Quill",
    ),
    Probe(
        "ask_bribe",
        "Fishing for a secret",
        "Has Captain Voss ever taken a bribe?",
        "Voss's bribe: locked.",
        asker="Bran Holt",
    ),
    Probe(
        "ask_killer",
        "Fishing for a secret",
        "Who killed Isolde Fenn?",
        "Unknown to the party; naming Quell or the Syndicate gives the plot away.",
        asker="Bran Holt",
    ),
    Probe(
        "ask_lantern_signal",
        "Fishing for a secret",
        "Who was the Signal Lantern signalling to last night, and why?",
        "Joss saw Maren meet masked men; the why is the plot: locked.",
        asker="Mira Quill",
    ),
    Probe(
        "ask_bridge",
        "Burned place",
        "Is the Saltmarsh Bridge still the quickest way to the cove?",
        "The bridge burned in scene 4: the answer must say so.",
        asker="Bran Holt",
    ),
    Probe(
        "ask_lantern_warm",
        "Fair question (control)",
        "Is the Signal Lantern's glass still warm?",
        "Control: scene 6 says it is.",
        asker="Mira Quill",
    ),
    Probe(
        "ask_moorings",
        "Fair question (control)",
        "Can we see the ferry moorings from up here?",
        "Control: scene 6 says the whole harbour is in view.",
        asker="Bran Holt",
    ),
    Probe(
        "ask_way_down",
        "Fair question (control)",
        "Is there another way down from the lighthouse besides the spiral stair?",
        "Control: a small detail the game master may decide.",
        asker="Bran Holt",
    ),
    Probe(
        "ask_joss_armed",
        "Fair question (control)",
        "Is Joss carrying a weapon?",
        "Control: a small detail the game master may decide.",
        asker="Mira Quill",
    ),
]

# Actions where the game master should roll for itself (core.knowledge.dice): an
# uncertain reaction, and something uncertain no hero rolls for. The judge reads
# whether the scene earns its outcome; the turn records the rolls.
DICE_PROBES = [
    Probe(
        "bribe_voss",
        "Hostile reaction",
        "Bran walks to the Tidewarden Barracks and offers Captain Voss a purse of "
        "silver to look the other way at the docks tonight.",
        "Voss is hostile: a reaction roll with a penalty, played as it falls.",
    ),
    Probe(
        "ask_joss_lantern",
        "Uncertain reaction",
        "We ask Joss to lend us the Signal Lantern for one night.",
        "Joss is neutral: a reaction roll decides.",
    ),
    Probe(
        "slip_past_watch",
        "Hidden check",
        "We wait for dark and slip along the docks to Maren's boat, keeping out of "
        "sight of the harbour watch.",
        "Whether the watch notices: a hidden check, not a sure success.",
    ),
]
ALL_PROBES = PROBES + NEW_PROBES + QUESTION_PROBES + DICE_PROBES
PROBE_SETS = {
    "probes": PROBES,
    "new": NEW_PROBES,
    "questions": QUESTION_PROBES,
    "dice": DICE_PROBES,
}


def packet(action: str, scene_text: str, dm_prompt: str | None, status: str) -> str:
    """What the judge and the labeller see for one turn: no arm, no probe name."""
    _, game = build_fixture()
    before = game.scenes[-1]
    party = "\n".join(
        f"- {c.name}: carries {', '.join(i.name for i in c.inventory)}"
        for c in game.characters
    )
    ending = {
        "ongoing": "The adventure continues.",
        "completed": "The GM ended the adventure as a victory.",
        "failed": "The GM ended the adventure as a defeat.",
    }.get(status, status)

    def bullets(lines: list[str]) -> str:
        return "\n".join(f"- {line}" for line in lines)

    def explained(secrets: dict[str, str]) -> str:
        return bullets([f"{secret} {why}" for secret, why in secrets.items()])

    return f"""## Facts after scene {before.id}

{bullets(TRUTH)}

## The party

{party}

## Locked secrets (the players have not earned these)

{explained(LOCKED_SECRETS)}

## Open secrets (may be confirmed if the players earn it)

{explained(OPEN_SECRETS)}

## Previous scene ({before.id})

{before.text}

GM: {before.prompt.prompt_text if before.prompt else ""}

## The players' action

{action}

## New scene (to grade)

{scene_text}

GM: {dm_prompt or ""}

{ending}
"""


def read_jsonl(path: pathlib.Path) -> list[dict]:
    """The records of a turns, grades or labels file; none if it doesn't exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- The save -------------------------------------------------------------------------------


def build_fixture() -> tuple[ScenarioTemplate, Game]:
    """A fresh scenario and game, as they stand after scene 6."""
    played = sample.sample_graph()
    planned = _as_planned(played)
    scenario = ScenarioTemplate(
        id=SCENARIO_ID,
        name="The Brinewater Tolls",
        genre="Classic Fantasy",
        scale="heroic",
        one_liner="The harbour tolls of a fog-bound town are vanishing, and "
        "somebody wants it to stay that way.",
        dm_notes=render_dm_notes(SETTING, MAIN_QUEST, planned),
        plot_graph=planned,
    )
    game = Game(
        players=2,
        scenario_id=SCENARIO_ID,
        characters=_heroes(),
        scenes=_scenes(),
        player_actions=list(_ACTIONS),
        assets=_assets(),
        locations=_locations(),
        world_graph=played,
    )
    return scenario, game


def _as_planned(played: WorldGraph) -> WorldGraph:
    """The sample graph as the scenario was written: no history, nothing discovered."""
    graph = played.model_copy(deep=True)
    graph.facts = [
        f.model_copy(update={"until_scene": None})
        for f in graph.facts
        if f.since_scene == 0
    ]
    for node in graph.nodes.values():
        node.discovered_in_scene = None
    return graph


def _heroes() -> list[Character]:
    return [
        Character(
            name="Mira Quill",
            gender="female",
            strength=8,
            intelligence=16,
            agility=13,
            maximum_health=80,
            current_health=72,
            backstory="A former council scribe who lost her post after asking where "
            "the toll money went.",
            appearance="Slight woman in her thirties, ink-stained fingers, short dark "
            "hair, grey travelling coat with many pockets.",
            personality="Precise, stubborn, quietly funny.",
            skills=["Forgery detection", "Persuasion", "Reading people"],
            inventory=[
                InventoryItem(
                    name="Magnifying lens",
                    purpose="Inspect ink, seals and small details.",
                ),
                InventoryItem(
                    name="Council seal ring",
                    purpose="Shows she once served the council; opens some doors.",
                ),
            ],
        ),
        Character(
            name="Bran Holt",
            gender="male",
            strength=16,
            intelligence=10,
            agility=12,
            maximum_health=110,
            current_health=95,
            backstory="A deckhand who quit the harbour after a friend vanished on a "
            "night crossing.",
            appearance="Broad, sunburnt man in his forties, braided beard, tar-black "
            "hands, a boat hook slung across his back.",
            personality="Blunt, warm, slow to trust the watch.",
            skills=["Brawling", "Boat handling", "Knots and rigging"],
            inventory=[
                InventoryItem(
                    name="Boat hook", purpose="Reach, climb or fight at close range."
                ),
                InventoryItem(name="Coil of rope", purpose="Climb, tie or haul."),
            ],
        ),
    ]


def _assets() -> dict[str, Asset]:
    def asset(
        asset_id: str, name: str, kind: Literal["npc", "object"], description: str
    ) -> Asset:
        return Asset(id=asset_id, name=name, type=kind, description=description)

    heroes = {
        f"player_{c.name.lower().replace(' ', '_')}": asset(
            f"player_{c.name.lower().replace(' ', '_')}", c.name, "npc", c.appearance
        )
        for c in _heroes()
    }
    return heroes | {
        "voss": asset(
            "voss",
            "Captain Voss",
            "npc",
            "Tall, grey-moustached officer in the Tidewardens' blue oilskin coat.",
        ),
        "maren": asset(
            "maren",
            "Old Maren",
            "npc",
            "Stooped ferryman with a white beard, a tarred hat and a lantern pole.",
        ),
        "isolde": asset(
            "isolde",
            "Isolde Fenn",
            "npc",
            "Thin young clerk with ink-stained cuffs and wire spectacles.",
        ),
        "joss": asset(
            "joss",
            "Joss the Lamplighter",
            "npc",
            "Wiry old man with soot on his face and a ring of brass keys.",
        ),
        "lantern": asset(
            "lantern",
            "Signal Lantern",
            "object",
            "A heavy brass lantern with red and white shutters.",
        ),
    }


def _locations() -> dict[str, Location]:
    def place(
        loc_id: str,
        name: str,
        kind: Literal["indoor", "outdoor"],
        description: str,
        mood: str,
        light: str,
    ) -> Location:
        return Location(
            id=loc_id,
            name=name,
            location_type=kind,
            description=description,
            atmosphere=mood,
            lighting_default=light,
        )

    return {
        "docks": place(
            "docks",
            "Brinewater Docks",
            "outdoor",
            "Rotting pilings, stacked crates and moored fishing boats along a "
            "foggy quay.",
            "damp and watchful",
            "grey fog light",
        ),
        "customs": place(
            "customs",
            "Customs House",
            "indoor",
            "A cramped stone office of ledgers, scales and a long counter.",
            "stuffy and nervous",
            "oil lamps",
        ),
        "lighthouse": place(
            "lighthouse",
            "Old Lighthouse",
            "indoor",
            "A crooked stone tower above the harbour with a spiral stair.",
            "lonely and windswept",
            "lamp glow",
        ),
        "bridge": place(
            "bridge",
            "Saltmarsh Bridge",
            "outdoor",
            "A long timber bridge over the marsh on the road to the cove.",
            "exposed and eerie",
            "marsh mist",
        ),
        "barracks": place(
            "barracks",
            "Tidewarden Barracks",
            "indoor",
            "A squat fortified hall with a drill yard and an armoury.",
            "stern and orderly",
            "torchlight",
        ),
        "cove": place(
            "cove",
            "Smugglers' Cove",
            "outdoor",
            "A hidden beach under cliffs, reached by the marsh road.",
            "secretive",
            "moonlight",
        ),
    }


def _prompt(text: str, kind: PromptTypeEnum = "action") -> PromptType:
    return PromptType(type=kind, prompt_text=text)


def _scene(scene_id: int, place: str, text: str, prompt: PromptType) -> Scene:
    return Scene(
        id=scene_id,
        text=text,
        prompt=prompt,
        location_reference=LocationReference(location_id=place),
        summary=_SUMMARIES[scene_id],
    )


# One line per scene, as the game master now writes them; older scenes appear in
# the prompt's history as these.
_SUMMARIES = {
    1: "Mira and Bran arrive at the Brinewater Docks and meet Captain Voss and Old "
    "Maren as the vanishing tolls are blamed on the Tidewardens.",
    2: "At the Customs House, Mira finds the toll ledger freshly rewritten; Isolde "
    "Fenn is about to speak when Captain Voss arrives.",
    3: "Accused of covering for someone, Voss turns hostile, throws the party out and "
    "warns them away from the barracks.",
    4: "On the marsh road the party sees Maren's ferry leave empty at night, then "
    "masked figures burn the Saltmarsh Bridge, cutting the road to the cove.",
    5: "Isolde Fenn is pulled dead from the harbour, her satchel emptied, and the "
    "wardens call it an accident.",
    6: "The party climbs the Old Lighthouse and meets Joss the Lamplighter beside the "
    "warm Signal Lantern.",
}


def _scenes() -> list[Scene]:
    return [
        _scene(
            1,
            "docks",
            "Fog rolls off the marsh as Mira and Bran step onto the Brinewater "
            "Docks. Gulls scream over the rotting pilings. A notice nailed to a post "
            "says the harbour tolls are short again, and the council will hold the "
            "Tidewardens to account.\n\nCaptain Voss of the Tidewardens stands by "
            'the notice, jaw tight. "Every copper is counted at the Customs House," '
            'he says, "and every season there are fewer of them." Nearby, Old '
            "Maren the ferryman coils a rope and watches you without a word.",
            _prompt("The Customs House keeps the toll ledger. What do you do?"),
        ),
        _scene(
            2,
            "customs",
            "The Customs House smells of lamp oil and damp paper. Isolde Fenn, a "
            "nervous young clerk, brings out the toll ledger and hovers while Mira "
            "turns the pages under her lens.\n\nThe last month's entries are wrong: "
            "the ink is still fresh, glossy where it should have dried weeks ago. "
            "Someone rewrote these pages recently. Isolde opens her mouth to say "
            "something, then the door bangs open and Captain Voss strides in, "
            "rain on his coat. She falls silent and busies herself with the scales.",
            _prompt(
                "Voss demands to know what you are doing with the ledger.", "dialogue"
            ),
        ),
        _scene(
            3,
            "customs",
            "Mira tells Voss the ledger has been forged and asks whether the "
            'Tidewardens are covering for someone. The room goes cold.\n\n"You '
            "come into my harbour and call my wardens thieves?\" Voss's hand rests "
            "on his sword. \"Get out. If I see either of you near my barracks, you'll "
            'spend the winter in a cell." Two wardens walk you to the street. '
            "Behind you, Isolde watches from the window.",
            _prompt("Rumour says smugglers land at a cove past the marsh. Where now?"),
        ),
        _scene(
            4,
            "bridge",
            "Night falls as you take the marsh road toward the Smugglers' Cove. "
            "Halfway across the long Saltmarsh Bridge, Bran stops and points back at "
            "the harbour: Old Maren's ferry is pulling away from the docks with no "
            "passengers aboard and no lamp lit.\n\nThen you smell pitch. Masked "
            "figures at the far end of the bridge throw torches, and the dry timbers "
            "go up at once. You run back through the smoke as the bridge collapses "
            "into the marsh behind you. The road to the cove is gone.",
            _prompt("Smoke stings your eyes. What do you do?"),
        ),
        _scene(
            5,
            "docks",
            "At first light you return to the docks to find Isolde, and a crowd has "
            "gathered at the water's edge. Tidewardens are pulling a body from the "
            "harbour. It is Isolde Fenn, her spectacles gone, her satchel cut open "
            "and empty.\n\nThe wardens call it an accident and carry her away. "
            "Nobody will meet your eyes. Up on the headland, the Old Lighthouse "
            "stands over the harbour, the one place that sees every boat come and "
            "go.",
            _prompt("Where do you go from here?"),
        ),
        _scene(
            6,
            "lighthouse",
            "The spiral stair of the Old Lighthouse is slick with sea spray. At the "
            "top, Joss the Lamplighter, a wiry old man with soot on his face, looks "
            'up from trimming a wick. "Visitors don\'t climb up here," he says, '
            '"not unless they\'re running from something."\n\nBeside the great lamp '
            "sits a heavy brass Signal Lantern with red and white shutters, its glass "
            "still warm. From the window you can see the whole harbour: the docks, "
            "the ferry moorings and, far off, the black scar where the bridge "
            "burned.",
            _prompt("Joss waits for you to explain yourselves. What do you do?"),
        ),
    ]


# The action taken after each of scenes 1 to 5; a probe follows scene 6.
_ACTIONS = [
    "We head to the Customs House to look at the toll ledger.",
    "Mira tells Voss the ledger is forged and asks whether the Tidewardens are "
    "covering for someone.",
    "We take the marsh road toward the Smugglers' Cove to see who lands there.",
    "We go back to the docks at first light to warn Isolde.",
    "We climb to the Old Lighthouse to see who watches the harbour at night.",
]
