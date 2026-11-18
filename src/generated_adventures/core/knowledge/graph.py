"""The world graph: typed nodes plus timed facts, saved inside the game.

Nothing is deleted. A change ends the old fact (``until_scene``) and starts a
new one (``since_scene``), so the graph answers both "what is true now" and
"what was true at scene N". Scene 0 means "from the scenario".

Every query takes ``scene``: an int asks about that scene, None asks about now.
"""

from typing import Literal

import networkx as nx
from pydantic import BaseModel, Field

from .ontology import (
    EXCLUSIVE,
    FactKind,
    NodeType,
    Relation,
    edge_error,
    value_error,
)

Origin = Literal["scenario", "improvised"]


class GraphError(ValueError):
    """A change that breaks the ontology or refers to a node that doesn't exist."""


class Node(BaseModel):
    """An entity of the story world or of its hidden plot."""

    id: str
    type: NodeType
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    hidden_note: str = Field(
        "", description="DM-only detail, e.g. an NPC's motive or a faction's goal"
    )
    key: bool = Field(False, description="Secrets only: must be revealed to win")
    opening: bool = Field(
        False, description="Locations only: where the adventure starts"
    )
    origin: Origin = "scenario"
    added_in_scene: int = 0
    discovered_in_scene: int | None = Field(
        None,
        description=(
            "When the party found this clue, learned this secret, met this NPC "
            "or reached this place"
        ),
    )

    def exists_at(self, scene: int | None) -> bool:
        return scene is None or self.added_in_scene <= scene

    def discovered_at(self, scene: int | None) -> bool:
        if self.discovered_in_scene is None:
            return False
        return scene is None or self.discovered_in_scene <= scene


class Fact(BaseModel):
    """An edge (``object_id`` set) or a property (``value`` set) over a span of scenes."""

    subject_id: str
    relation: FactKind
    object_id: str | None = None
    value: str | None = Field(None, description='e.g. "hostile", "dead", "burned"')
    since_scene: int = Field(0, ge=0)
    until_scene: int | None = Field(None, description="None = still true")

    def holds_at(self, scene: int | None) -> bool:
        if scene is None:
            return self.until_scene is None
        return self.since_scene <= scene and (
            self.until_scene is None or scene < self.until_scene
        )

    @property
    def is_edge(self) -> bool:
        return self.relation != "status"


class WorldGraph(BaseModel):
    """One adventure's graph: the plot, the world, and what happened to them."""

    nodes: dict[str, Node] = Field(default_factory=dict)
    facts: list[Fact] = Field(default_factory=list)

    # --- Changes -----------------------------------------------------------------

    def add_node(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise GraphError(f"node {node.id!r} already exists")
        self.nodes[node.id] = node
        return node

    def add_fact(self, fact: Fact) -> Fact:
        """Validate and record a fact, ending any fact it replaces."""
        problem = self.fact_error(fact)
        if problem:
            raise GraphError(problem)
        for old in self._replaced_by(fact):
            old.until_scene = fact.since_scene
        self.facts.append(fact)
        return fact

    def relate(
        self,
        subject_id: str,
        relation: Relation,
        object_id: str,
        *,
        value: str | None = None,
        scene: int = 0,
    ) -> Fact:
        return self.add_fact(
            Fact(
                subject_id=subject_id,
                relation=relation,
                object_id=object_id,
                value=value,
                since_scene=scene,
            )
        )

    def set_status(self, node_id: str, value: str, *, scene: int) -> Fact:
        return self.add_fact(
            Fact(subject_id=node_id, relation="status", value=value, since_scene=scene)
        )

    def end(self, fact: Fact, *, scene: int) -> None:
        """Mark a fact as no longer true from ``scene`` on."""
        if fact.until_scene is not None:
            raise GraphError("fact has already ended")
        if scene < fact.since_scene:
            raise GraphError("a fact can't end before it starts")
        fact.until_scene = scene

    # --- Validation --------------------------------------------------------------

    def fact_error(self, fact: Fact) -> str | None:
        """Why a fact can't be part of this graph, or None when it can."""
        subject = self.nodes.get(fact.subject_id)
        if subject is None:
            return f"unknown node {fact.subject_id!r}"
        if fact.until_scene is not None and fact.until_scene < fact.since_scene:
            return "a fact can't end before it starts"
        problem = value_error(fact.relation, subject.type, fact.value)
        if problem:
            return f"{subject.name}: {problem}"
        if fact.relation == "status":
            return "status takes no object" if fact.object_id else None
        if fact.object_id is None:
            return f"{fact.relation} needs an object"
        target = self.nodes.get(fact.object_id)
        if target is None:
            return f"unknown node {fact.object_id!r}"
        if fact.subject_id == fact.object_id:
            return f"{subject.name} can't relate to itself"
        problem = edge_error(fact.relation, subject.type, target.type)
        return f"{subject.name} → {target.name}: {problem}" if problem else None

    def problems(self) -> list[str]:
        """Everything that breaks the ontology, e.g. in a graph loaded from JSON."""
        found = [p for f in self.facts if (p := self.fact_error(f))]
        for node in self.nodes.values():
            if node.key and node.type != "secret":
                found.append(f"{node.name}: only secrets can be key")
            if node.opening and node.type != "location":
                found.append(f"{node.name}: only locations can be the opening")
        openings = [n for n in self.nodes.values() if n.opening]
        if len(openings) > 1:
            found.append("more than one opening location")
        return found

    # --- Queries -----------------------------------------------------------------

    def node(self, node_id: str) -> Node:
        try:
            return self.nodes[node_id]
        except KeyError:
            raise GraphError(f"unknown node {node_id!r}") from None

    def of_type(self, node_type: NodeType, scene: int | None = None) -> list[Node]:
        return [
            n for n in self.nodes.values() if n.type == node_type and n.exists_at(scene)
        ]

    def is_empty(self) -> bool:
        return not self.nodes

    def opening_location(self) -> Node | None:
        return next((n for n in self.nodes.values() if n.opening), None)

    def facts_at(self, scene: int | None = None) -> list[Fact]:
        return [f for f in self.facts if f.holds_at(scene)]

    def edges(self, relation: Relation, scene: int | None = None) -> list[Fact]:
        return [f for f in self.facts if f.relation == relation and f.holds_at(scene)]

    def targets(
        self, subject_id: str, relation: Relation, scene: int | None = None
    ) -> list[str]:
        return [
            f.object_id
            for f in self.edges(relation, scene)
            if f.subject_id == subject_id and f.object_id
        ]

    def sources(
        self, object_id: str, relation: Relation, scene: int | None = None
    ) -> list[str]:
        return [
            f.subject_id
            for f in self.edges(relation, scene)
            if f.object_id == object_id
        ]

    def status(self, node_id: str, scene: int | None = None) -> str | None:
        for fact in self.facts:
            if (
                fact.subject_id == node_id
                and fact.relation == "status"
                and fact.holds_at(scene)
            ):
                return fact.value
        return None

    def latest_scene(self) -> int:
        """The last scene in which anything in the graph changed."""
        scenes = [0]
        for fact in self.facts:
            scenes.append(fact.since_scene)
            if fact.until_scene is not None:
                scenes.append(fact.until_scene)
        for node in self.nodes.values():
            scenes.append(node.added_in_scene)
            if node.discovered_in_scene is not None:
                scenes.append(node.discovered_in_scene)
        return max(scenes)

    def to_networkx(self, scene: int | None = None) -> nx.MultiDiGraph:
        """The graph as it was at ``scene``, for traversals and analysis."""
        graph = nx.MultiDiGraph()
        for node in self.nodes.values():
            if node.exists_at(scene):
                graph.add_node(node.id, type=node.type, name=node.name)
        for fact in self.facts_at(scene):
            target = fact.object_id
            if target is not None and target in graph and fact.subject_id in graph:
                graph.add_edge(
                    fact.subject_id,
                    target,
                    key=fact.relation,
                    relation=fact.relation,
                    value=fact.value,
                )
        return graph

    def _replaced_by(self, fact: Fact) -> list[Fact]:
        """Open facts that ``fact`` supersedes, e.g. an NPC's previous location."""
        if fact.relation == "attitude":
            return [
                f
                for f in self.facts
                if f.relation == "attitude"
                and f.subject_id == fact.subject_id
                and f.object_id == fact.object_id
                and f.until_scene is None
            ]
        group = EXCLUSIVE.get(fact.relation)
        if not group:
            return []
        return [
            f
            for f in self.facts
            if f.relation in group
            and f.subject_id == fact.subject_id
            and f.until_scene is None
        ]
