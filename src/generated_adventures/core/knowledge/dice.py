"""The game master's dice: what a roll means, decided in code.

The model decides when something is uncertain enough to roll for; code decides
what the number means, so an outcome can't be softened after the fact. That
matters because a language model leans toward what pleases the players: guards
that never notice, hostile people who help anyway.

A hidden check is a d10 against a target set by its difficulty. A reaction is
2d6 plus the character's attitude toward the party from the story graph, read
as a band from hostile to eager.
"""

from typing import Literal

from .graph import WorldGraph
from .turns import find

Difficulty = Literal["easy", "normal", "hard"]
CHECK_TARGETS: dict[str, int] = {"easy": 4, "normal": 6, "hard": 8}  # on a d10
ATTITUDE_MODIFIERS = {"hostile": -2, "neutral": 0, "ally": 2}
# Highest total for each band, lowest first.
REACTIONS = [
    (3, "hostile: refuses, and works against the party"),
    (6, "unfriendly: refuses, or helps only at a price"),
    (9, "unsure: listens, but wants something first"),
    (11, "friendly: helps"),
    (99, "eager: helps fully, maybe more than asked"),
]


def check(what: str, roll: int, difficulty: Difficulty) -> str:
    target = CHECK_TARGETS[difficulty]
    outcome = "success" if roll >= target else "failure"
    return f"{what}: d10 = {roll}, needs {target}+ ({difficulty}): {outcome}"


def reaction(graph: WorldGraph, scene: int, name: str, dice: tuple[int, int]) -> str:
    """How ``name`` reacts to the party, from two d6 and its attitude."""
    npc = find(graph, name, ("npc",))
    if npc is not None and graph.status(npc, scene) == "dead":
        return f"{graph.nodes[npc].name} is dead and can't react."
    attitude = attitude_to_party(graph, npc, scene) if npc else None
    modifier = ATTITUDE_MODIFIERS.get(attitude or "neutral", 0)
    total = sum(dice) + modifier
    band = next(text for top, text in REACTIONS if total <= top)
    who = graph.nodes[npc].name if npc else name
    return (
        f"{who} ({attitude or 'no attitude yet'} toward the party): "
        f"2d6 = {dice[0]} + {dice[1]}, {modifier:+d} = {total}: {band}"
    )


def attitude_to_party(graph: WorldGraph, npc_id: str, scene: int) -> str | None:
    heroes = {h.id for h in graph.of_type("hero", scene)}
    for fact in graph.edges("attitude", scene):
        if fact.subject_id == npc_id and fact.object_id in heroes:
            return fact.value
    return None
