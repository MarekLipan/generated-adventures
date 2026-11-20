"""One turn's report from the game master, checked against the graph and applied.

The game master reports what a scene changed as data: clues found, secrets
revealed, facts that started (a death, a new attitude, a move), who spoke and
whether the adventure ended. Nothing is applied blindly. ``check_turn`` resolves
the names to nodes and checks each change against the rules; ``apply_turn``
writes the accepted ones into the graph. Every decision is logged with its
reason, so the save can answer "why did the graph change, or not?".

Some rejections are *violations*: problems the players would read in the scene
itself, such as a secret coming out too early. The game asks for the scene again
once when there are any (see ``core.game``).
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from .graph import Fact, WorldGraph
from .ontology import ATTITUDES, NodeType, value_error
from .plot import normalize_name
from .rules import is_available, party_location, reachable_clues, route_exists

ChangeKind = Literal["status", "attitude", "located_in", "held_by"]

# Words that name the whole party as an attitude's target.
PARTY_WORDS = frozenset({"party", "heroes", "the party", "the heroes"})


class FactChange(BaseModel):
    """A fact that started in this scene, with nodes given by name."""

    subject: str = Field(..., description="Who or what changed, by exact name")
    kind: ChangeKind = Field(
        ...,
        description="status: died, went missing, was destroyed or burned (value); "
        "attitude: toward a hero, 'party' or a faction (target, value ally, "
        "neutral or hostile); located_in: moved to a location (target); "
        "held_by: an item now carried by an NPC (target)",
    )
    target: str | None = Field(None, description="The other node, by exact name")
    value: str | None = Field(None, description="The new status or attitude")


class TurnReport(BaseModel):
    """What one scene changed, as the game master reported it."""

    clues_found: list[str] = Field(default_factory=list)
    secrets_revealed: list[str] = Field(default_factory=list)
    fact_changes: list[FactChange] = Field(default_factory=list)
    location_id: str | None = None
    speakers: list[str] = Field(default_factory=list)
    ending: bool = False


class LogEntry(BaseModel):
    """One decision about the graph in a turn."""

    change: str
    accepted: bool
    reason: str = ""


class GraphLog(BaseModel):
    """What a turn did to the graph, saved on its scene for the viewer."""

    entries: list[LogEntry] = Field(default_factory=list)
    violations: list[str] = Field(
        default_factory=list, description="Problems the players could read in the scene"
    )
    retried_for: list[str] = Field(
        default_factory=list,
        description="The problems the scene was asked for again for, once",
    )
    ending_blocked: bool = False


@dataclass
class TurnCheck:
    """The outcome of checking one report: what to apply and what went wrong."""

    log: GraphLog = field(default_factory=GraphLog)
    clues: list[str] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    met: list[str] = field(default_factory=list)
    ending_allowed: bool = True

    @property
    def violations(self) -> list[str]:
        return self.log.violations

    def accept(self, change: str) -> None:
        self.log.entries.append(LogEntry(change=change, accepted=True))

    def reject(self, change: str, reason: str, violation: bool = False) -> None:
        self.log.entries.append(LogEntry(change=change, accepted=False, reason=reason))
        if violation:
            self.log.violations.append(f"{change}: {reason}")


def check_turn(graph: WorldGraph, scene: int, report: TurnReport) -> TurnCheck:
    """Check a scene's report against the graph as it stood before the scene."""
    check = TurnCheck()
    before = scene - 1
    where = _check_location(graph, scene, report, check)
    _check_clues(graph, before, where, report, check)
    _check_secrets(graph, scene, report, check)
    _check_facts(graph, scene, report, check)
    _check_speakers(graph, before, report, check)
    _check_ending(graph, before, report, check)
    return check


def apply_turn(graph: WorldGraph, scene: int, check: TurnCheck) -> None:
    """Write a checked turn's accepted changes into the graph."""
    for node_id in check.clues + check.secrets + check.met:
        node = graph.nodes[node_id]
        if node.discovered_in_scene is None:
            node.discovered_in_scene = scene
    for fact in check.facts:
        graph.add_fact(fact)


# --- Names ------------------------------------------------------------------------


def find(graph: WorldGraph, name: str, types: tuple[NodeType, ...]) -> str | None:
    """The id of the node of one of ``types`` that ``name`` refers to, if any.

    Matches the id, the name or an alias, ignoring case, punctuation and a
    leading article, then falls back to the same words in any order.
    """
    wanted = normalize_name(name)
    if not wanted:
        return None
    candidates = [n for n in graph.nodes.values() if n.type in types]
    for node in candidates:
        names = [node.id, node.name, *node.aliases]
        if wanted in (normalize_name(n) for n in names):
            return node.id
    words = _words(wanted)
    for node in candidates:
        if any(_words(normalize_name(n)) == words for n in [node.name, *node.aliases]):
            return node.id
    return None


def _words(normalized: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", normalized))


# --- Checks -------------------------------------------------------------------------


def _check_clues(
    graph: WorldGraph,
    before: int,
    where: str | None,
    report: TurnReport,
    check: TurnCheck,
) -> None:
    """A clue counts where the plot puts it: found via something at the party's
    location or one step away. Anywhere goes while the party's location is unknown.
    """
    here = (
        None if where is None else {c.id for c in reachable_clues(graph, where, before)}
    )
    for name in report.clues_found:
        change = f"Clue found: {name}"
        clue = find(graph, name, ("clue",))
        if clue is None:
            check.reject(change, "no clue by that name")
        elif graph.nodes[clue].discovered_at(before) or clue in check.clues:
            continue
        elif not is_available(graph, clue, before):
            check.reject(change, f"it is {graph.status(clue, before)}")
        elif here is not None and where is not None and clue not in here:
            sources = ", ".join(
                graph.nodes[s].name for s in graph.targets(clue, "found_via", before)
            )
            check.reject(
                change,
                f"it can only be found via {sources}, out of reach from "
                f"{graph.nodes[where].name}",
                violation=True,
            )
        else:
            check.clues.append(clue)
            check.accept(change)


def _check_secrets(
    graph: WorldGraph, scene: int, report: TurnReport, check: TurnCheck
) -> None:
    before = scene - 1
    for name in report.secrets_revealed:
        change = f"Secret revealed: {name}"
        secret = find(graph, name, ("secret",))
        if secret is None:
            check.reject(change, "no secret by that name")
            continue
        if graph.nodes[secret].discovered_at(before) or secret in check.secrets:
            continue
        hidden = [
            graph.nodes[p].name
            for p in graph.targets(secret, "depends_on", before)
            if not graph.nodes[p].discovered_at(before)
        ]
        clue_found = any(
            graph.nodes[c].discovered_at(before) or c in check.clues
            for c in graph.sources(secret, "reveals", before)
        )
        if hidden:
            check.reject(
                change,
                "the party hasn't earned it: it can only come out after "
                + ", ".join(f"'{p}'" for p in hidden),
                violation=True,
            )
        elif not clue_found:
            check.reject(
                change,
                "the party hasn't earned it: none of its clues has been found",
                violation=True,
            )
        else:
            check.secrets.append(secret)
            check.accept(change)


def _check_facts(
    graph: WorldGraph, scene: int, report: TurnReport, check: TurnCheck
) -> None:
    before = scene - 1
    for change in report.fact_changes:
        label = _describe(change)
        subject = find(
            graph,
            change.subject,
            ("npc", "item", "location", "faction", "hero", "clue"),
        )
        if subject is None:
            check.reject(label, f"no one or nothing called '{change.subject}'")
            continue
        if graph.status(subject, before) == "dead":
            check.reject(label, f"{graph.nodes[subject].name} is dead")
            continue
        facts = _facts_for(graph, scene, subject, change)
        if isinstance(facts, str):
            check.reject(label, facts)
            continue
        problems = [p for f in facts if (p := graph.fact_error(f))]
        if problems:
            check.reject(label, problems[0])
        else:
            check.facts.extend(facts)
            check.accept(label)


def _facts_for(
    graph: WorldGraph, scene: int, subject: str, change: FactChange
) -> list[Fact] | str:
    """The facts a change stands for, or why it can't be one."""
    if change.kind == "status":
        problem = value_error("status", graph.nodes[subject].type, change.value)
        if problem:
            return problem
        return [
            Fact(
                subject_id=subject,
                relation="status",
                value=change.value,
                since_scene=scene,
            )
        ]
    if not change.target:
        return f"{change.kind} needs a target"
    if change.kind == "attitude":
        if change.value not in ATTITUDES:
            return f"attitude must be one of {', '.join(ATTITUDES)}"
        if normalize_name(change.target) in {normalize_name(w) for w in PARTY_WORDS}:
            targets = [h.id for h in graph.of_type("hero")]
        else:
            target = find(graph, change.target, ("hero", "faction"))
            if target is None:
                return f"no hero or faction called '{change.target}'"
            targets = [target]
        return [
            Fact(
                subject_id=subject,
                relation="attitude",
                object_id=t,
                value=change.value,
                since_scene=scene,
            )
            for t in targets
        ]
    types: tuple[NodeType, ...] = (
        ("location",) if change.kind == "located_in" else ("npc",)
    )
    target = find(graph, change.target, types)
    if target is None:
        return f"no {types[0]} called '{change.target}'"
    if graph.status(target, scene - 1) == "dead":
        return f"{graph.nodes[target].name} is dead"
    return [
        Fact(
            subject_id=subject,
            relation=change.kind,
            object_id=target,
            since_scene=scene,
        )
    ]


def _check_location(
    graph: WorldGraph, scene: int, report: TurnReport, check: TurnCheck
) -> str | None:
    """The scene's location moves the party there, if an open route leads there.

    Returns where the party is during the scene, or None when the graph can't
    tell.
    """
    before = scene - 1
    start = party_location(graph, before)
    place = report.location_id
    node = graph.nodes.get(place) if place else None
    if place is None or node is None or node.type != "location":
        return start
    if start is not None and not route_exists(graph, start, place, before):
        check.reject(
            f"The party travels to {node.name}",
            f"no open route leads there from {graph.nodes[start].name}",
            violation=True,
        )
        return start
    for hero in graph.of_type("hero"):
        if place not in graph.targets(hero.id, "located_in", scene - 1):
            check.facts.append(
                Fact(
                    subject_id=hero.id,
                    relation="located_in",
                    object_id=place,
                    since_scene=scene,
                )
            )
    check.met.append(place)
    return place


def _check_speakers(
    graph: WorldGraph, before: int, report: TurnReport, check: TurnCheck
) -> None:
    """The dead don't talk; anyone else who speaks has now been met."""
    for name in dict.fromkeys(report.speakers):
        npc = find(graph, name, ("npc",))
        if npc is None:
            continue
        if graph.status(npc, before) == "dead":
            check.reject(
                f"{graph.nodes[npc].name} speaks",
                f"{graph.nodes[npc].name} is dead",
                violation=True,
            )
        else:
            check.met.append(npc)


def _check_ending(
    graph: WorldGraph, before: int, report: TurnReport, check: TurnCheck
) -> None:
    """Victory needs every key secret, counting the ones revealed in this scene."""
    hidden = [
        s.name
        for s in graph.of_type("secret")
        if s.key and not s.discovered_at(before) and s.id not in check.secrets
    ]
    check.ending_allowed = not hidden
    if report.ending and hidden:
        check.log.ending_blocked = True
        check.reject(
            "The adventure ends in victory",
            f"the main quest isn't done: {len(hidden)} key secret(s) are still hidden",
            violation=True,
        )


def _describe(change: FactChange) -> str:
    if change.kind == "status":
        return f"{change.subject} is now {change.value}"
    if change.kind == "attitude":
        return f"{change.subject} is now {change.value} toward {change.target}"
    if change.kind == "located_in":
        return f"{change.subject} is now at {change.target}"
    return f"{change.subject} is now carried by {change.target}"
