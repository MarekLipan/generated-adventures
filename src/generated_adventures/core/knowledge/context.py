"""WORLD STATE: the story graph as the game master's prompt shows it each turn.

It replaces the plot part of the scenario's DM notes, which describe the plot as
it was written, before play: they still place a dead NPC at her desk. Built from
the live graph, WORLD STATE says what is true now, what the party can reach, and
for each secret whether it is out, may come out now, or is locked and why.

While graphs are small it shows every fact that is still true. Selecting by the
player's action comes later, if the evaluation or graph size calls for it.
"""

from .graph import Node, WorldGraph
from .rules import connected_locations, party_location, reachable_clues

GONE_STATUSES = {"dead", "missing", "destroyed", "burned"}


def world_state(graph: WorldGraph, scene: int) -> str:
    """The graph as it stands after ``scene``, as prompt text."""
    if graph.is_empty():
        return ""
    sections = [
        f"WORLD STATE after scene {scene} (current: this overrides any earlier notes)",
        _party(graph, scene),
        _people(graph, scene),
        _places(graph, scene),
        _items(graph, scene),
        _secrets(graph, scene),
        _clues(graph, scene),
    ]
    return "\n\n".join(s for s in sections if s) + "\n"


def _name(graph: WorldGraph, node_id: str) -> str:
    return graph.nodes[node_id].name


def _names(graph: WorldGraph, ids) -> str:
    return ", ".join(sorted(_name(graph, i) for i in ids))


def _since(graph: WorldGraph, node: Node, relation: str, scene: int) -> int | None:
    """The scene a node's current fact of ``relation`` started in, if after scene 0."""
    for fact in graph.facts:
        if (
            fact.subject_id == node.id
            and fact.relation == relation
            and fact.holds_at(scene)
            and fact.since_scene > 0
        ):
            return fact.since_scene
    return None


def _party(graph: WorldGraph, scene: int) -> str:
    here = party_location(graph, scene)
    if here is None:
        return "Party: location unknown."
    routes = connected_locations(graph, here, scene)
    route_text = (
        f"Open routes from here: {_names(graph, routes)}."
        if routes
        else "No open routes from here."
    )
    return (
        f"Party: at {_name(graph, here)}. {route_text} The party only reaches places "
        "an open route leads to, and carries only what its character sheets list."
    )


def _people(graph: WorldGraph, scene: int) -> str:
    lines = []
    for npc in graph.of_type("npc", scene):
        status = graph.status(npc.id, scene) or "alive"
        if status == "dead":
            since = _since(graph, npc, "status", scene)
            when = f" since scene {since}" if since else ""
            lines.append(f"- {npc.name}: DEAD{when}. Can't speak, act or appear alive.")
            continue
        parts = [npc.name]
        if factions := graph.targets(npc.id, "member_of", scene):
            parts[0] += f" ({_names(graph, factions)})"
        details = [status]
        if places := graph.targets(npc.id, "located_in", scene):
            details.append(f"at {_names(graph, places)}")
        attitudes = {
            f.value
            for f in graph.edges("attitude", scene)
            if f.subject_id == npc.id and graph.nodes[str(f.object_id)].type == "hero"
        }
        if len(attitudes) == 1:
            attitude = attitudes.pop()
            since = _since(graph, npc, "attitude", scene)
            details.append(
                f"{attitude} toward the party"
                + (f" since scene {since}" if since else "")
            )
        if not npc.discovered_at(scene):
            details.append("the party hasn't met them")
        line = f"- {parts[0]}: {'; '.join(details)}."
        if npc.description:
            line += f" {npc.description}"
        if npc.hidden_note:
            line += f" Hidden: {npc.hidden_note}"
        lines.append(line)
    return "People:\n" + "\n".join(lines) if lines else ""


def _places(graph: WorldGraph, scene: int) -> str:
    lines = []
    for place in graph.of_type("location", scene):
        status = graph.status(place.id, scene)
        state = f" {status.upper()}" if status else ""
        since = _since(graph, place, "status", scene) if status else None
        when = f" since scene {since}" if since else ""
        routes = connected_locations(graph, place.id, scene)
        route_text = (
            f" Routes: {_names(graph, routes)}." if routes else " No open routes."
        )
        visited = "" if place.discovered_at(scene) else " Not visited yet."
        condition = f"{state}{when}." if status else ""
        lines.append(f"- {place.name}:{condition}{route_text}{visited}")
    return "Places:\n" + "\n".join(lines) if lines else ""


def _items(graph: WorldGraph, scene: int) -> str:
    lines = []
    for item in graph.of_type("item", scene):
        status = graph.status(item.id, scene)
        if status in GONE_STATUSES:
            lines.append(f"- {item.name}: {status.upper()}.")
            continue
        holder = graph.targets(item.id, "held_by", scene)
        place = graph.targets(item.id, "located_in", scene)
        where = (
            f"carried by {_names(graph, holder)}"
            if holder
            else f"at {_names(graph, place)}"
            if place
            else "whereabouts unknown"
        )
        lines.append(f"- {item.name}: {where}. The party doesn't have it.")
    return "Items:\n" + "\n".join(lines) if lines else ""


def _secrets(graph: WorldGraph, scene: int) -> str:
    lines = []
    for secret in graph.of_type("secret", scene):
        key = " (key)" if secret.key else ""
        if secret.discovered_at(scene):
            lines.append(
                f'- "{secret.name}"{key}: REVEALED in scene {secret.discovered_in_scene}.'
            )
            continue
        hidden = [
            _name(graph, p)
            for p in graph.targets(secret.id, "depends_on", scene)
            if not graph.nodes[p].discovered_at(scene)
        ]
        found = [
            c
            for c in graph.sources(secret.id, "reveals", scene)
            if graph.nodes[c].discovered_at(scene)
        ]
        if hidden:
            state = (
                "LOCKED until "
                + ", ".join(f'"{h}"' for h in hidden)
                + " has come out. Hints only."
            )
        elif not found:
            state = "LOCKED: none of its clues has been found. Hints only."
        else:
            state = (
                "may be revealed now, when the players' action earns it (clue found: "
                + "; ".join(f'"{_name(graph, c)}"' for c in found)
                + ")."
            )
        lines.append(f'- "{secret.name}"{key}: {state}')
    if not lines:
        return ""
    return (
        "Secrets (never state, confirm or plainly point to a LOCKED one, in the "
        "narration or through a character):\n" + "\n".join(lines)
    )


def _clues(graph: WorldGraph, scene: int) -> str:
    here = party_location(graph, scene)
    reachable = (
        {c.id for c in reachable_clues(graph, here, scene)}
        if here is not None
        else None
    )
    found, near, far = [], [], []
    for clue in graph.of_type("clue", scene):
        secret = _names(graph, graph.targets(clue.id, "reveals", scene))
        if clue.discovered_at(scene):
            found.append(
                f'- "{clue.name}" (scene {clue.discovered_in_scene}; {secret})'
            )
            continue
        via = _names(graph, graph.targets(clue.id, "found_via", scene))
        status = graph.status(clue.id, scene)
        if status in GONE_STATUSES:
            continue
        line = f'- "{clue.name}" (found via {via}; reveals: {secret})'
        if reachable is None or clue.id in reachable:
            near.append(line)
        else:
            far.append(line)
    parts = []
    if found:
        parts.append("Clues found:\n" + "\n".join(found))
    if near:
        parts.append("Clues within reach (here or one step away):\n" + "\n".join(near))
    if far:
        parts.append("Clues out of reach for now:\n" + "\n".join(far))
    return "\n\n".join(parts)
