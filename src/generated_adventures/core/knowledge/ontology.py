"""Node types, relations and the endpoints each relation allows."""

from typing import Literal, get_args

NodeType = Literal["hero", "npc", "faction", "location", "item", "clue", "secret"]

Relation = Literal[
    "reveals",
    "depends_on",
    "knows",
    "found_via",
    "points_to",
    "member_of",
    "attitude",
    "located_in",
    "held_by",
    "connected_to",
]

# A fact is either an edge (one of the relations) or a changing property.
FactKind = Literal[Relation, "status"]

Attitude = Literal["ally", "neutral", "hostile"]
NpcStatus = Literal["alive", "dead", "missing", "unknown"]

NODE_TYPES: tuple[NodeType, ...] = get_args(NodeType)
RELATIONS: tuple[Relation, ...] = get_args(Relation)
ATTITUDES: tuple[Attitude, ...] = get_args(Attitude)
NPC_STATUSES: tuple[NpcStatus, ...] = get_args(NpcStatus)

# Allowed (source types, target types) per relation. The single source of truth
# for both validation and the docs' relation table.
ENDPOINTS: dict[Relation, tuple[frozenset[NodeType], frozenset[NodeType]]] = {
    "reveals": (frozenset({"clue"}), frozenset({"secret"})),
    "depends_on": (frozenset({"secret"}), frozenset({"secret"})),
    "knows": (frozenset({"npc"}), frozenset({"secret"})),
    "found_via": (frozenset({"clue"}), frozenset({"location", "npc", "item"})),
    "points_to": (frozenset({"clue"}), frozenset({"location", "npc"})),
    "member_of": (frozenset({"npc"}), frozenset({"faction"})),
    "attitude": (frozenset({"npc", "faction"}), frozenset({"hero", "faction"})),
    "located_in": (frozenset({"npc", "item", "hero"}), frozenset({"location"})),
    "held_by": (frozenset({"item"}), frozenset({"npc"})),
    "connected_to": (frozenset({"location"}), frozenset({"location"})),
}

# Relations where a subject has one current value: setting a new one ends the
# old one. An item is either somewhere or held by someone, never both.
EXCLUSIVE: dict[FactKind, frozenset[FactKind]] = {
    "located_in": frozenset({"located_in", "held_by"}),
    "held_by": frozenset({"located_in", "held_by"}),
    "status": frozenset({"status"}),
}

# Plot relations that only scenario creation may add.
SCENARIO_ONLY: frozenset[Relation] = frozenset({"depends_on"})

# Statuses that take a node out of play: a clue can't be found via it.
UNAVAILABLE_STATUSES: frozenset[str] = frozenset({"dead", "missing", "destroyed"})


def edge_error(relation: Relation, source: NodeType, target: NodeType) -> str | None:
    """Why an edge breaks the ontology, or None when it's allowed."""
    sources, targets = ENDPOINTS[relation]
    if source not in sources:
        return f"{relation} can't start at a {source} (allowed: {_list(sources)})"
    if target not in targets:
        return f"{relation} can't point to a {target} (allowed: {_list(targets)})"
    return None


def value_error(kind: FactKind, subject: NodeType, value: str | None) -> str | None:
    """Why a fact's value is invalid for its kind, or None when it's fine."""
    if kind == "attitude" and value not in ATTITUDES:
        return f"attitude must be one of {', '.join(ATTITUDES)}, not {value!r}"
    if kind == "status":
        if not value:
            return "status needs a value"
        if subject == "npc" and value not in NPC_STATUSES:
            return f"NPC status must be one of {', '.join(NPC_STATUSES)}, not {value!r}"
    elif kind != "attitude" and value is not None:
        return f"{kind} takes no value"
    return None


def _list(types: frozenset[NodeType]) -> str:
    return ", ".join(sorted(types))
