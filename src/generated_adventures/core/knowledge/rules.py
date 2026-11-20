"""Rules derived from the graph. They're computed when needed, never stored.

``scene`` works as in graph.py: an int asks about that scene, None about now.
"""

from collections import deque
from dataclasses import dataclass, field

import networkx as nx

from .graph import Node, WorldGraph
from .ontology import UNAVAILABLE_STATUSES

STUCK_AFTER_SCENES = 3
MIN_CLUES_PER_KEY_SECRET = 3
MIN_CLUE_SOURCES_PER_KEY_SECRET = 2


# --- Plot progress ------------------------------------------------------------------


def revealable_secrets(graph: WorldGraph, scene: int | None = None) -> list[Node]:
    """Unrevealed secrets with a found clue and all their prerequisites revealed."""
    return [
        secret
        for secret in graph.of_type("secret", scene)
        if not secret.discovered_at(scene)
        and _prerequisites_revealed(graph, secret.id, scene)
        and _has_found_clue(graph, secret.id, scene)
    ]


def open_threads(graph: WorldGraph, scene: int | None = None) -> list[Node]:
    """Unrevealed secrets the party already has a clue for."""
    return [
        secret
        for secret in graph.of_type("secret", scene)
        if not secret.discovered_at(scene) and _has_found_clue(graph, secret.id, scene)
    ]


def ending_allowed(graph: WorldGraph, scene: int | None = None) -> bool:
    """True once every key secret is revealed. Always true for an empty graph."""
    return all(s.discovered_at(scene) for s in graph.of_type("secret", scene) if s.key)


def is_stuck(
    graph: WorldGraph, current_scene: int, window: int = STUCK_AFTER_SCENES
) -> bool:
    """True when the party found no clue in the last ``window`` scenes."""
    if graph.is_empty() or current_scene < window:
        return False
    found = [
        c.discovered_in_scene
        for c in graph.of_type("clue", current_scene)
        if c.discovered_in_scene is not None and c.discovered_in_scene <= current_scene
    ]
    return current_scene - max(found, default=0) >= window


def started_in(
    graph: WorldGraph, node_id: str, relation: str, scene: int | None = None
) -> int | None:
    """The scene a node's current fact of ``relation`` started in, if after scene 0."""
    for fact in graph.facts:
        if (
            fact.subject_id == node_id
            and fact.relation == relation
            and fact.holds_at(scene)
            and fact.since_scene > 0
        ):
            return fact.since_scene
    return None


# --- Where the party can go and what it can find ----------------------------------------


def party_location(graph: WorldGraph, scene: int | None = None) -> str | None:
    """Where the heroes are, or None when the graph doesn't say."""
    for hero in graph.of_type("hero", scene):
        places = graph.targets(hero.id, "located_in", scene)
        if places:
            return places[0]
    return None


def is_available(graph: WorldGraph, node_id: str, scene: int | None = None) -> bool:
    """False for dead or missing NPCs and destroyed items or clues."""
    return graph.status(node_id, scene) not in UNAVAILABLE_STATUSES


def connected_locations(
    graph: WorldGraph, location_id: str, scene: int | None = None
) -> set[str]:
    """Locations one step away. Travel works both ways along ``connected_to``."""
    linked = set(graph.targets(location_id, "connected_to", scene))
    linked.update(graph.sources(location_id, "connected_to", scene))
    return linked


def route_exists(
    graph: WorldGraph, start: str, goal: str, scene: int | None = None
) -> bool:
    """True when ``goal`` can be reached from ``start`` along open connections."""
    seen, queue = {start}, deque([start])
    while queue:
        place = queue.popleft()
        if place == goal:
            return True
        for nxt in connected_locations(graph, place, scene) - seen:
            seen.add(nxt)
            queue.append(nxt)
    return False


def present_at(
    graph: WorldGraph, location_id: str, scene: int | None = None
) -> set[str]:
    """The location plus the available NPCs and items there, and what those NPCs hold."""
    present = {location_id}
    for subject_id in graph.sources(location_id, "located_in", scene):
        if graph.node(subject_id).type in ("npc", "item") and is_available(
            graph, subject_id, scene
        ):
            present.add(subject_id)
    for npc_id in [p for p in present if graph.node(p).type == "npc"]:
        present.update(
            item
            for item in graph.sources(npc_id, "held_by", scene)
            if is_available(graph, item, scene)
        )
    return present


def reachable_clues(
    graph: WorldGraph, location_id: str, scene: int | None = None
) -> list[Node]:
    """Unfound clues at this location or one step away."""
    places = {location_id} | connected_locations(graph, location_id, scene)
    sources: set[str] = set()
    for place in places:
        sources |= present_at(graph, place, scene)
    return [
        clue
        for clue in graph.of_type("clue", scene)
        if not clue.discovered_at(scene)
        and is_available(graph, clue.id, scene)
        and sources.intersection(graph.targets(clue.id, "found_via", scene))
    ]


# --- Solvability ------------------------------------------------------------------------


@dataclass
class Solvability:
    """The outcome of simulating play from a starting location."""

    reachable: set[str] = field(default_factory=set)
    clues: set[str] = field(default_factory=set)
    secrets: set[str] = field(default_factory=set)
    unsolved_key_secrets: list[str] = field(default_factory=list)

    @property
    def solvable(self) -> bool:
        return not self.unsolved_key_secrets


def simulate_play(
    graph: WorldGraph, start_id: str | None = None, scene: int | None = None
) -> Solvability:
    """Play out everything the party could still find, from ``start_id`` onwards.

    Starts from what's already discovered, travels along ``connected_to`` and
    ``points_to``, finds every clue found via a reachable node and reveals the
    secrets whose rules are met, until nothing new turns up. The start defaults
    to the party's location, then the opening location.
    """
    start = start_id or party_location(graph, scene)
    if start is None and (opening := graph.opening_location()):
        start = opening.id
    clues = {c.id for c in graph.of_type("clue", scene) if c.discovered_at(scene)}
    secrets = {s.id for s in graph.of_type("secret", scene) if s.discovered_at(scene)}
    reachable: set[str] = set()

    if start is not None:
        visited: set[str] = set()
        to_visit: deque[str] = deque([start])
        while True:
            while to_visit:
                place = to_visit.popleft()
                if place in visited:
                    continue
                visited.add(place)
                reachable |= present_at(graph, place, scene)
                to_visit.extend(connected_locations(graph, place, scene) - visited)

            new_clues = {
                c.id
                for c in graph.of_type("clue", scene)
                if c.id not in clues
                and is_available(graph, c.id, scene)
                and reachable.intersection(graph.targets(c.id, "found_via", scene))
            }
            clues |= new_clues
            secrets |= _reveal_all(graph, clues, secrets, scene)

            # Clues send the party to places and people it couldn't reach before.
            for clue_id in new_clues:
                for target in graph.targets(clue_id, "points_to", scene):
                    if not is_available(graph, target, scene):
                        continue
                    if graph.node(target).type == "location":
                        to_visit.append(target)
                    else:
                        reachable.add(target)
                        to_visit.extend(graph.targets(target, "located_in", scene))
            if not new_clues and not to_visit:
                break

    unsolved = [
        s.id for s in graph.of_type("secret", scene) if s.key and s.id not in secrets
    ]
    return Solvability(reachable, clues, secrets, unsolved)


# --- Checks on a freshly generated scenario ------------------------------------------


def dependency_cycles(graph: WorldGraph) -> list[list[str]]:
    """Secrets that depend on each other in a loop, as lists of names."""
    deps = nx.DiGraph()
    for fact in graph.facts:
        if fact.relation == "depends_on" and fact.object_id:
            deps.add_edge(fact.subject_id, fact.object_id)
    return [
        [graph.node(str(n)).name for n in cycle] for cycle in nx.simple_cycles(deps)
    ]


def three_clue_problems(graph: WorldGraph, scene: int | None = None) -> list[str]:
    """Key secrets with too few clues, or with every clue found in the same place."""
    problems = []
    for secret in graph.of_type("secret", scene):
        if not secret.key:
            continue
        clue_ids = graph.sources(secret.id, "reveals", scene)
        places = {
            place for c in clue_ids for place in graph.targets(c, "found_via", scene)
        }
        if len(clue_ids) < MIN_CLUES_PER_KEY_SECRET:
            problems.append(
                f'"{secret.name}" has {len(clue_ids)} clues, '
                f"needs {MIN_CLUES_PER_KEY_SECRET}"
            )
        elif len(places) < MIN_CLUE_SOURCES_PER_KEY_SECRET:
            problems.append(
                f'"{secret.name}" can only be found via {len(places)} place or person, '
                f"needs {MIN_CLUE_SOURCES_PER_KEY_SECRET}"
            )
    return problems


def scenario_problems(graph: WorldGraph) -> list[str]:
    """Everything wrong with a scenario's plot graph. Empty means it's playable."""
    problems = graph.problems()
    opening = graph.opening_location()
    if opening is None:
        problems.append("no opening location")
    if not any(s.key for s in graph.of_type("secret", 0)):
        problems.append("no key secret")
    problems += [
        "secrets depend on each other in a loop: " + " → ".join(cycle)
        for cycle in dependency_cycles(graph)
    ]
    problems += three_clue_problems(graph, 0)
    if opening is not None:
        result = simulate_play(graph, opening.id, scene=0)
        problems += [
            f'"{graph.node(s).name}" can\'t be reached from {opening.name}'
            for s in result.unsolved_key_secrets
        ]
    return problems


# --- Helpers ------------------------------------------------------------------------


def _prerequisites_revealed(
    graph: WorldGraph, secret_id: str, scene: int | None
) -> bool:
    return all(
        graph.node(p).discovered_at(scene)
        for p in graph.targets(secret_id, "depends_on", scene)
    )


def _has_found_clue(graph: WorldGraph, secret_id: str, scene: int | None) -> bool:
    return any(
        graph.node(c).discovered_at(scene)
        for c in graph.sources(secret_id, "reveals", scene)
    )


def _reveal_all(
    graph: WorldGraph, clues: set[str], secrets: set[str], scene: int | None
) -> set[str]:
    """Secrets revealed by ``clues``, following prerequisites until nothing changes."""
    revealed = set(secrets)
    changed = True
    while changed:
        changed = False
        for secret in graph.of_type("secret", scene):
            if secret.id in revealed:
                continue
            prerequisites = graph.targets(secret.id, "depends_on", scene)
            has_clue = clues.intersection(graph.sources(secret.id, "reveals", scene))
            if has_clue and all(p in revealed for p in prerequisites):
                revealed.add(secret.id)
                changed = True
    return revealed - secrets
