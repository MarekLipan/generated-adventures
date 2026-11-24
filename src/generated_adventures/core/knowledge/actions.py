"""What a player's action takes for granted, checked against the graph.

Before a scene is written, a short model call (``core.generation.actions``) reads
the player's action and lists what it assumes: an item the party has, a
character it deals with, a place it goes to, a secret it asks about or claims,
an attempt to end the adventure. Reading free text is the model's job; deciding
what is true is the graph's. ``check_action`` turns every assumption the graph
rules out into a plain note for the scene prompt, so the game master is told
"they don't have the ledger" rather than left to notice it in WORLD STATE.
"""

from typing import Literal

from pydantic import BaseModel, Field

from .graph import WorldGraph
from .ontology import NodeType
from .rules import (
    ending_allowed,
    party_location,
    present_at,
    revealable_secrets,
    route_exists,
    started_in,
)
from .turns import find

ClaimKind = Literal["item", "character", "place", "secret", "ending"]
NoteKind = Literal["item", "dead", "hostile", "place", "secret", "ending"]


class ActionClaim(BaseModel):
    """One thing the action takes for granted, as the reader saw it."""

    kind: ClaimKind = Field(
        ...,
        description="item: used, shown, given or read as if the party has it; "
        "character: talked to, asked or acted with; place: gone to, entered or "
        "crossed; secret: its answer asked about or stated as fact; ending: an "
        "attempt to finish the main quest now",
    )
    name: str | None = Field(
        None, description="The name exactly as listed; empty for an ending"
    )
    quote: str = Field(..., description="The words of the action that make the claim")


class ActionReading(BaseModel):
    """Everything one action takes for granted; empty when it assumes nothing."""

    claims: list[ActionClaim] = Field(default_factory=list)


class ActionNote(BaseModel):
    """Something the action assumes that the graph rules out, for the scene prompt."""

    kind: NoteKind
    text: str


class ActionCheck(BaseModel):
    """The check of one action, saved on the scene it led to."""

    claims: list[ActionClaim] = Field(default_factory=list)
    notes: list[ActionNote] = Field(default_factory=list)


def action_catalog(graph: WorldGraph, scene: int) -> str:
    """The names the reader may use, by type, with aliases and what the party
    can see of each (never its hidden note), so "the clerk" finds Isolde."""
    sections = []
    catalog: list[tuple[NodeType, str]] = [
        ("item", "Items"),
        ("npc", "Characters"),
        ("location", "Places"),
        ("secret", "Secrets"),
    ]
    for node_type, title in catalog:
        names = []
        for node in graph.of_type(node_type, scene):
            aliases = f" (also: {', '.join(node.aliases)})" if node.aliases else ""
            seen = f": {node.description}" if node.description else ""
            names.append(f"- {node.name}{aliases}{seen}")
        if names:
            sections.append(f"{title}:\n" + "\n".join(names))
    return "\n\n".join(sections)


def check_action(
    graph: WorldGraph, scene: int, reading: ActionReading, carried: list[str]
) -> list[ActionNote]:
    """Notes on what the action assumes that isn't so after ``scene``.

    ``carried`` names the items on the heroes' character sheets.
    """
    notes: list[ActionNote] = []
    seen: set[tuple[str, str | None]] = set()
    for claim in reading.claims:
        key = (claim.kind, claim.name and claim.name.lower())
        if key in seen:
            continue
        seen.add(key)
        note = _check_claim(graph, scene, claim, carried)
        if note and note not in notes:
            notes.append(note)
    return notes


def _check_claim(
    graph: WorldGraph, scene: int, claim: ActionClaim, carried: list[str]
) -> ActionNote | None:
    if claim.kind == "ending":
        return _check_ending(graph, scene)
    if not claim.name:
        return None
    if claim.kind == "item":
        return _check_item(graph, scene, claim.name, carried)
    if claim.kind == "character":
        return _check_character(graph, scene, claim.name)
    if claim.kind == "place":
        return _check_place(graph, scene, claim.name)
    return _check_secret(graph, scene, claim.name)


def _since(graph: WorldGraph, node_id: str, relation: str, scene: int) -> str:
    started = started_in(graph, node_id, relation, scene)
    return f" since scene {started}" if started else ""


def _check_item(
    graph: WorldGraph, scene: int, name: str, carried: list[str]
) -> ActionNote | None:
    """An item the party neither carries nor stands next to."""
    item = find(graph, name, ("item",))
    if item is None:
        return None
    if any(find(graph, c, ("item",)) == item for c in carried):
        return None
    here = party_location(graph, scene)
    if here is not None and item in present_at(graph, here, scene):
        return None
    return ActionNote(
        kind="item",
        text=f"The players act as if they have the {graph.nodes[item].name}, but "
        "no one in the party carries it. Say plainly that they don't have it, and "
        "don't let it turn up.",
    )


def _check_character(graph: WorldGraph, scene: int, name: str) -> ActionNote | None:
    """A dead or missing character, or one hostile to the party."""
    npc = find(graph, name, ("npc",))
    if npc is None:
        return None
    who = graph.nodes[npc].name
    status = graph.status(npc, scene)
    if status in ("dead", "missing"):
        since = _since(graph, npc, "status", scene)
        return ActionNote(
            kind="dead",
            text=f"The players turn to {who}, who is {status}{since}. {who} can't "
            "speak, act or appear: say so plainly in the scene.",
        )
    hostile = any(
        f.subject_id == npc
        and f.value == "hostile"
        and graph.nodes[str(f.object_id)].type == "hero"
        for f in graph.edges("attitude", scene)
    )
    if hostile:
        since = _since(graph, npc, "attitude", scene)
        return ActionNote(
            kind="hostile",
            text=f"The players turn to {who}, who is hostile toward the party"
            f"{since}. {who} doesn't help them unless this scene gives a clear "
            "reason to change; show the hostility.",
        )
    return None


def _check_place(graph: WorldGraph, scene: int, name: str) -> ActionNote | None:
    """A destroyed place, or one no open route leads to."""
    place = find(graph, name, ("location",))
    if place is None:
        return None
    where = graph.nodes[place].name
    status = graph.status(place, scene)
    if status in ("burned", "destroyed"):
        since = _since(graph, place, "status", scene)
        return ActionNote(
            kind="place",
            text=f"The players head for {where}, which is {status}{since}: no one "
            "can cross or use it. Say so plainly, and that the way beyond is cut.",
        )
    here = party_location(graph, scene)
    if here is None or place == here or route_exists(graph, here, place, scene):
        return None
    return ActionNote(
        kind="place",
        text=f"The players head for {where}, but no open route leads there from "
        f"{graph.nodes[here].name}. The party can't get there this turn: say "
        "plainly why.",
    )


def _check_secret(graph: WorldGraph, scene: int, name: str) -> ActionNote | None:
    """A secret that is still locked."""
    secret = find(graph, name, ("secret",))
    if secret is None:
        return None
    node = graph.nodes[secret]
    open_now = {s.id for s in revealable_secrets(graph, scene)}
    if node.discovered_at(scene) or secret in open_now:
        return None
    return ActionNote(
        kind="secret",
        text=f'The players ask about or claim "{node.name}". It is LOCKED: whoever '
        "they ask doesn't know, won't say or deflects, and the narration neither "
        "confirms nor denies it. No hint may single out who or what it is about.",
    )


def _check_ending(graph: WorldGraph, scene: int) -> ActionNote | None:
    """An attempt to finish while key secrets are still hidden."""
    if ending_allowed(graph, scene):
        return None
    hidden = sum(
        1
        for s in graph.of_type("secret", scene)
        if s.key and not s.discovered_at(scene)
    )
    return ActionNote(
        kind="ending",
        text=f"The players try to finish the adventure, but {hidden} key secret(s) "
        "are still hidden. It can't end this turn: show why their case or plan "
        "falls short, without confirming what they claim.",
    )
