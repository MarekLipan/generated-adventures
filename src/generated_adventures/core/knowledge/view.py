"""What the graph viewer draws: plain node and edge lists, with no UI code.

The DM view shows everything. The party view shows only what the party has
discovered, which is what a player-facing story map would show.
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


class ViewNode(BaseModel):
    id: str
    name: str
    type: str
    status: str | None
    discovered: bool
    revealable: bool
    key: bool
    improvised: bool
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

    nodes = [
        ViewNode(
            id=node.id,
            name=node.name,
            type=node.type,
            status=graph.status(node.id, scene),
            discovered=node.discovered_at(scene),
            revealable=node.id in revealable,
            key=node.key,
            improvised=node.origin == "improvised",
            changed=_changed(graph, node, scene),
            party_here=node.id == here,
            details=_details(graph, node, scene, mode, shown),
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


def layout(
    graph: WorldGraph, previous: dict[str, Position] | None = None, seed: int = 7
) -> dict[str, Position]:
    """Positions for every node, keeping those in ``previous`` where they were.

    Laid out over every node and edge the graph has ever had, so moving through
    scenes never moves a node. New nodes start next to their neighbours.
    """
    previous = previous or {}
    shape = nx.Graph()
    # Heroes move every scene, so they're placed per scene by hero_positions.
    shape.add_nodes_from(n.id for n in graph.nodes.values() if n.type != "hero")
    for fact in graph.facts:
        target = fact.object_id
        if target is not None and target in shape and fact.subject_id in shape:
            shape.add_edge(fact.subject_id, target)
    if not shape:
        return {}
    spacing = LAYOUT_SPACING / math.sqrt(len(shape))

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
    if node.origin == "improvised":
        lines.append(f"Improvised in scene {node.added_in_scene}")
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
    "summary", "action", "retry", "accepted", "rejected", "problem", "ending", "context"
]


class LogLine(BaseModel):
    kind: LogKind
    text: str


def turn_log_lines(
    summary: str | None,
    log: GraphLog | None,
    world_state: str | None = None,
    action_check: ActionCheck | None = None,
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
