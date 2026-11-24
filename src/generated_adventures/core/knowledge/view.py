"""What the graph viewer and the story map draw: plain node and edge lists, with no
UI code.

The DM view shows everything. The party view is what the players' story map
shows: only what the party has seen for itself (see ``_party_edges`` and
``_seen_status``), so it never gives the plot away.
"""

import math
import random
from typing import Literal

import networkx as nx
from pydantic import BaseModel

from . import rules
from .actions import ActionCheck
from .graph import Fact, Node, WorldGraph
from .turns import GraphLog

ViewMode = Literal["dm", "party"]
Position = tuple[float, float]

# Spring layout's ideal edge length, relative to networkx's default of 1/sqrt(n).
LAYOUT_SPACING = 2.2
# How far heroes sit from the party's location, in layout units (about [-1, 1]).
HERO_OFFSET = 0.12
# The story map draws pictures rather than dots, so it needs more room.
MAP_SPACING = 3.5

RELATION_LABELS: dict[str, str] = {
    "reveals": "reveals",
    "depends_on": "depends on",
    "knows": "knows",
    "found_via": "found via",
    "points_to": "points to",
    "member_of": "member of",
    "attitude": "attitude",
    "located_in": "located in",
    "held_by": "held by",
    "connected_to": "connected to",
}

# Relations the party can see for itself once it knows both ends: the roads between
# places it has been, and what a clue it found was found via, reveals or points to.
# The rest (who belongs to whom, who knows what, attitudes, whereabouts) would give
# the plot away, e.g. Quell `member_of` a faction the party has only heard of.
PARTY_RELATIONS = {"connected_to", "found_via", "reveals", "points_to"}
# The party's own link to what it discovered: where it was at the time.
FOUND_AT = "found_at"
FOUND_AT_LABELS = {
    "npc": "met at",
    "faction": "heard of at",
    "item": "found at",
    "clue": "found at",
    "secret": "learned at",
}
# The story map's details panel, from the other end of a link.
INCOMING_LABELS = {
    "connected_to": "Connected to",
    "found_via": "Clue found here:",
    "reveals": "Revealed by:",
    "points_to": "A lead from:",
}
FOUND_IN_LABELS = {
    "location": "First reached",
    "npc": "Met",
    "faction": "First heard of",
    "item": "Found",
    "clue": "Found",
    "secret": "Learned",
}


class ViewNode(BaseModel):
    id: str
    name: str
    type: str
    status: str | None
    discovered: bool
    revealable: bool
    key: bool
    changed: bool
    party_here: bool
    details: list[str]


class ViewEdge(BaseModel):
    source: str
    target: str
    relation: str
    label: str
    value: str | None
    ended: bool
    changed: bool


class GraphView(BaseModel):
    scene: int
    latest_scene: int
    mode: ViewMode
    nodes: list[ViewNode]
    edges: list[ViewEdge]
    party_location: str | None
    ending_allowed: bool
    stuck: bool


def build_view(
    graph: WorldGraph,
    scene: int,
    mode: ViewMode = "dm",
    *,
    include_ended: bool = False,
    latest_scene: int | None = None,
) -> GraphView:
    """The graph as it stood at ``scene``, filtered for ``mode``."""
    latest = max(graph.latest_scene(), latest_scene or 0)
    revealable = {s.id for s in rules.revealable_secrets(graph, scene)}
    here = rules.party_location(graph, scene)

    def visible(node: Node) -> bool:
        if not node.exists_at(scene):
            return False
        return mode == "dm" or node.discovered_at(scene)

    shown = {n.id: n for n in graph.nodes.values() if visible(n)}
    if mode == "party":
        edges = _party_edges(graph, scene, shown)
    else:
        edges = _dm_edges(graph, scene, shown, include_ended)

    nodes = [
        ViewNode(
            id=node.id,
            name=node.name,
            type=node.type,
            status=graph.status(node.id, scene)
            if mode == "dm"
            else _seen_status(graph, node, scene),
            discovered=node.discovered_at(scene),
            revealable=mode == "dm" and node.id in revealable,
            key=node.key,
            # For the party, only what it found: a fact it didn't see is no news.
            changed=_changed(graph, node, scene)
            if mode == "dm"
            else scene > 0 and node.discovered_in_scene == scene,
            party_here=node.id == here,
            details=_details(graph, node, scene, mode, shown)
            if mode == "dm"
            else _party_details(graph, node, scene, edges, shown),
        )
        for node in shown.values()
    ]
    return GraphView(
        scene=scene,
        latest_scene=latest,
        mode=mode,
        nodes=nodes,
        edges=edges,
        party_location=here,
        ending_allowed=rules.ending_allowed(graph, scene),
        stuck=rules.is_stuck(graph, scene),
    )


def _dm_edges(
    graph: WorldGraph, scene: int, shown: dict[str, Node], include_ended: bool
) -> list[ViewEdge]:
    """Every fact between two shown nodes."""
    edges: list[ViewEdge] = []
    for fact in graph.facts:
        if not fact.is_edge or fact.object_id is None or fact.since_scene > scene:
            continue
        if fact.subject_id not in shown or fact.object_id not in shown:
            continue
        ended = not fact.holds_at(scene)
        if ended and not include_ended:
            continue
        # Heroes travel every scene; their trail would bury the rest of the graph.
        if ended and shown[fact.subject_id].type == "hero":
            continue
        edges.append(
            ViewEdge(
                source=fact.subject_id,
                target=fact.object_id,
                relation=fact.relation,
                label=_edge_label(fact),
                value=fact.value,
                ended=ended,
                changed=scene > 0 and fact.since_scene == scene,
            )
        )
    return edges


def _party_edges(
    graph: WorldGraph, scene: int, shown: dict[str, Node]
) -> list[ViewEdge]:
    """The links the party can see: PARTY_RELATIONS between nodes it knows, where
    it stands, and where it was when it met each person or found each thing that
    nothing else ties to the map."""
    edges: list[ViewEdge] = []
    linked: set[str] = set()
    for fact in graph.facts:
        if fact.relation not in PARTY_RELATIONS or fact.object_id is None:
            continue
        if fact.subject_id not in shown or fact.object_id not in shown:
            continue
        if not fact.holds_at(scene):
            continue
        edges.append(
            ViewEdge(
                source=fact.subject_id,
                target=fact.object_id,
                relation=fact.relation,
                label=_edge_label(fact),
                value=None,
                ended=False,
                changed=False,
            )
        )
        linked |= {fact.subject_id, fact.object_id}

    here = rules.party_location(graph, scene)
    for node in shown.values():
        if node.type == "hero":
            if here is not None:
                edges.append(_party_edge(node.id, here, "located_in", "at", False))
            continue
        label = FOUND_AT_LABELS.get(node.type)
        found_in = node.discovered_in_scene
        if label is None or found_in is None:
            continue  # a place, or the party knew it from the start
        if node.id in linked and node.type != "npc":
            continue  # a clue found via something on the map, a secret it revealed
        place = rules.party_location(graph, found_in)
        if place in shown and place != node.id:
            edges.append(
                _party_edge(node.id, place, FOUND_AT, label, found_in == scene)
            )
    return edges


def _party_edge(
    source: str, target: str, relation: str, label: str, changed: bool
) -> ViewEdge:
    return ViewEdge(
        source=source,
        target=target,
        relation=relation,
        label=label,
        value=None,
        ended=False,
        changed=changed,
    )


def _seen_status(graph: WorldGraph, node: Node, scene: int) -> str | None:
    """The latest status the party saw for itself, so it never learns of a death or
    a fire from the map: it was at the place, or with the person, while the
    status held."""
    seen = None
    for fact in graph.facts:
        if fact.subject_id != node.id or fact.relation != "status":
            continue
        for s in range(fact.since_scene, scene + 1):
            if fact.holds_at(s) and _party_was_there(graph, node, s):
                seen = fact.value
                break
    return seen


def _party_was_there(graph: WorldGraph, node: Node, scene: int) -> bool:
    here = rules.party_location(graph, scene)
    if here is None:
        return False
    if node.type == "location":
        return node.id == here
    return here in graph.targets(node.id, "located_in", scene)


def _party_details(
    graph: WorldGraph,
    node: Node,
    scene: int,
    edges: list[ViewEdge],
    shown: dict[str, Node],
) -> list[str]:
    """What the party knows about a node, for the story map's details panel."""
    lines = [node.description] if node.description else []
    if node.aliases:
        lines.append("Also called: " + ", ".join(node.aliases))
    status = _seen_status(graph, node, scene)
    if status not in (None, "alive", "unknown"):
        lines.append(f"Last seen: {status}")
    for edge in edges:
        if edge.source == node.id:
            lines.append(f"{edge.label.capitalize()} {shown[edge.target].name}")
        elif edge.target == node.id and edge.relation in INCOMING_LABELS:
            lines.append(f"{INCOMING_LABELS[edge.relation]} {shown[edge.source].name}")
    found_in = node.discovered_in_scene
    if found_in and node.type in FOUND_IN_LABELS:
        lines.append(f"{FOUND_IN_LABELS[node.type]} in scene {found_in}")
    return lines


MAP_SECTIONS = {
    "location": "Places",
    "npc": "People",
    "faction": "Factions",
    "item": "Items",
    "clue": "Clues",
    "secret": "Truths uncovered",
}


def party_map_text(graph: WorldGraph, scene: int) -> str:
    """The story map as text, for an AI player: the party view, so no spoilers."""
    view = build_view(graph, scene, "party", latest_scene=scene)
    lines = []
    for node_type, title in MAP_SECTIONS.items():
        nodes = [n for n in view.nodes if n.type == node_type]
        if nodes:
            lines.append(f"{title}:")
        for node in nodes:
            name = node.name + (" (the party is here)" if node.party_here else "")
            details = "; ".join(d.rstrip(".") for d in node.details)
            lines.append(f"- {name}" + (f": {details}" if details else ""))
    return "\n".join(lines) or "Nothing yet: the party hasn't found anything."


def layout(
    graph: WorldGraph, previous: dict[str, Position] | None = None, seed: int = 7
) -> dict[str, Position]:
    """Positions for every node, keeping those in ``previous`` where they were.

    Laid out over every node and edge the graph has ever had, so moving through
    scenes never moves a node. New nodes start next to their neighbours.
    """
    # Heroes move every scene, so they're placed per scene by hero_positions.
    nodes = [n.id for n in graph.nodes.values() if n.type != "hero"]
    links = [(f.subject_id, f.object_id) for f in graph.facts if f.object_id]
    return _spring(nodes, links, previous, seed)


def view_layout(
    view: GraphView, previous: dict[str, Position] | None = None, seed: int = 7
) -> dict[str, Position]:
    """Positions from the view's own nodes and edges, for the story map: a layout
    of the whole graph would place people by links the party can't see."""
    nodes = [n.id for n in view.nodes if n.type != "hero"]
    links = [(e.source, e.target) for e in view.edges]
    return _spring(nodes, links, previous, seed, MAP_SPACING)


def _spring(
    nodes: list[str],
    links: list[tuple[str, str]],
    previous: dict[str, Position] | None,
    seed: int,
    spacing_factor: float = LAYOUT_SPACING,
) -> dict[str, Position]:
    previous = previous or {}
    shape = nx.Graph()
    shape.add_nodes_from(nodes)
    for source, target in links:
        if target in shape and source in shape:
            shape.add_edge(source, target)
    if not shape:
        return {}
    spacing = spacing_factor / math.sqrt(len(shape))

    known = {n: previous[n] for n in shape if n in previous}
    if len(known) == len(shape):
        return known
    if not known:
        positions = nx.spring_layout(shape, k=spacing, seed=seed, iterations=300)
        return {n: (float(x), float(y)) for n, (x, y) in positions.items()}

    rng = random.Random(seed)
    start = dict(known)
    for node in shape:
        if node in start:
            continue
        placed = [known[n] for n in shape.neighbors(node) if n in known]
        cx = sum(p[0] for p in placed) / len(placed) if placed else 0.0
        cy = sum(p[1] for p in placed) / len(placed) if placed else 0.0
        angle = rng.uniform(0, 2 * math.pi)
        start[node] = (cx + 0.1 * math.cos(angle), cy + 0.1 * math.sin(angle))
    positions = nx.spring_layout(
        shape, k=spacing, pos=start, fixed=list(known), seed=seed, iterations=100
    )
    return {n: (float(x), float(y)) for n, (x, y) in positions.items()}


def hero_positions(
    view: GraphView, positions: dict[str, Position]
) -> dict[str, Position]:
    """Heroes stacked just left of the party's location at the view's scene.

    Stacked rather than side by side, so their labels don't overlap.
    """
    heroes = [n.id for n in view.nodes if n.type == "hero"]
    if not heroes:
        return {}
    x, y = positions.get(view.party_location or "", (0.0, 0.0))
    return {
        hero: (x - HERO_OFFSET, y - HERO_OFFSET / 2 + HERO_OFFSET * i)
        for i, hero in enumerate(heroes)
    }


# --- Helpers ------------------------------------------------------------------------


def _edge_label(fact: Fact) -> str:
    label = RELATION_LABELS.get(fact.relation, fact.relation)
    return f"{label}: {fact.value}" if fact.value else label


def _changed(graph: WorldGraph, node: Node, scene: int) -> bool:
    if scene == 0:
        return False
    if node.added_in_scene == scene or node.discovered_in_scene == scene:
        return True
    return any(
        node.id in (f.subject_id, f.object_id)
        and (f.since_scene == scene or f.until_scene == scene)
        and not (
            f.relation == "located_in" and graph.nodes[f.subject_id].type == "hero"
        )
        for f in graph.facts
    )


def _span(fact: Fact, scene: int) -> str:
    start = (
        "from the start" if fact.since_scene == 0 else f"from scene {fact.since_scene}"
    )
    if fact.until_scene is not None and fact.until_scene <= scene:
        return f"{start}, until scene {fact.until_scene}"
    return start


def _details(
    graph: WorldGraph,
    node: Node,
    scene: int,
    mode: ViewMode,
    shown: dict[str, Node],
) -> list[str]:
    """Lines for the details panel when the node is clicked."""
    lines = [node.type.capitalize() + (" · key" if node.key else "")]
    if node.description:
        lines.append(node.description)
    if mode == "dm" and node.hidden_note:
        lines.append(f"Hidden: {node.hidden_note}")
    if node.aliases:
        lines.append("Also called: " + ", ".join(node.aliases))
    if node.type != "hero":
        lines.append(
            f"Discovered in scene {node.discovered_in_scene}"
            if node.discovered_at(scene)
            else "Not discovered yet"
        )

    for fact in graph.facts:
        if fact.since_scene > scene:
            continue
        span = _span(fact, scene)
        if fact.relation == "status" and fact.subject_id == node.id:
            lines.append(f"status: {fact.value} ({span})")
        elif fact.is_edge and fact.object_id is not None:
            if fact.subject_id == node.id and fact.object_id in shown:
                other = graph.nodes[fact.object_id].name
                lines.append(f"{_edge_label(fact)} {other} ({span})")
            elif fact.object_id == node.id and fact.subject_id in shown:
                other = graph.nodes[fact.subject_id].name
                lines.append(f"{other} {_edge_label(fact)} this ({span})")
    return lines


# --- Turn log -----------------------------------------------------------------------

LogKind = Literal[
    "summary",
    "action",
    "roll",
    "retry",
    "accepted",
    "rejected",
    "problem",
    "ending",
    "context",
]


class LogLine(BaseModel):
    kind: LogKind
    text: str


def turn_log_lines(
    summary: str | None,
    log: GraphLog | None,
    world_state: str | None = None,
    action_check: ActionCheck | None = None,
    gm_rolls: list[str] | None = None,
) -> list[LogLine]:
    """What one scene did to the graph, as lines for the viewer's turn log: the
    notes on the player's action first, the WORLD STATE the scene was written
    from last."""
    lines = [LogLine(kind="summary", text=summary)] if summary else []
    if action_check:
        lines += [
            LogLine(kind="action", text=f"Action check: {n.text}")
            for n in action_check.notes
        ]
    lines += [LogLine(kind="roll", text=f"GM rolled: {r}") for r in gm_rolls or []]
    context = [LogLine(kind="context", text=world_state)] if world_state else []
    if log is None:
        return lines + context
    lines += [
        LogLine(kind="retry", text=f"Asked again for: {p}") for p in log.retried_for
    ]
    for entry in log.entries:
        if entry.accepted:
            lines.append(LogLine(kind="accepted", text=entry.change))
        else:
            lines.append(
                LogLine(kind="rejected", text=f"{entry.change}: {entry.reason}")
            )
    lines += [
        LogLine(kind="problem", text=f"Left in the scene: {v}") for v in log.violations
    ]
    if log.ending_blocked:
        lines.append(
            LogLine(kind="ending", text="Victory blocked: key secrets are still hidden")
        )
    return lines + context
