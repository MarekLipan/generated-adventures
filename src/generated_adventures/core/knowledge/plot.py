"""The plot as the scenario LLM writes it, and the graph code builds from it.

The model describes the plot as lists of named things that refer to each other
by name. Code resolves the names, builds the graph, checks it against the
ontology and the rules, and renders the DM notes from it. The graph is the
source and the markdown is a view, so nothing is extracted from prose.
"""

import re
from dataclasses import dataclass
from typing import Literal

import networkx as nx
from pydantic import BaseModel, Field

from . import rules
from .graph import GraphError, Node, WorldGraph
from .ontology import NodeType, Relation

# Stands in for the party in a scenario's graph; each game swaps in its heroes.
PARTY_ID = "party"

# --- What the LLM writes ------------------------------------------------------------------


class PlotLocation(BaseModel):
    name: str = Field(..., description="Unique name of the place")
    description: str = Field(..., description="One sentence: what the place is")
    connected_to: list[str] = Field(
        default_factory=list,
        description="Names of the other locations the party can travel to directly "
        "from here. Travel works both ways, so list each connection once.",
    )
    opening: bool = Field(
        False,
        description="True for exactly ONE location: where the adventure starts",
    )


class PlotFaction(BaseModel):
    name: str = Field(..., description="Unique name of the group")
    description: str = Field(..., description="One sentence: who they are, publicly")
    goal: str = Field(..., description="What they secretly want (DM only)")
    rivals: list[str] = Field(
        default_factory=list, description="Names of factions they're hostile to"
    )


class PlotNpc(BaseModel):
    name: str = Field(..., description="Full name, unique in this scenario")
    description: str = Field(
        ..., description="One sentence: their role and what the party sees"
    )
    motive: str = Field(..., description="What they really want or hide (DM only)")
    location: str = Field(..., description="Name of the location where they start")
    faction: str | None = Field(None, description="Name of their faction, if any")
    attitude: Literal["ally", "neutral", "hostile"] = Field(
        "neutral", description="How they treat the party at the start"
    )
    knows: list[str] = Field(
        default_factory=list, description="Names of the secrets this NPC knows"
    )


class PlotItem(BaseModel):
    name: str = Field(..., description="Unique name of an object that matters")
    description: str = Field(..., description="One sentence: what it is")
    location: str | None = Field(
        None, description="Name of the location where it is, if no one holds it"
    )
    held_by: str | None = Field(None, description="Name of the NPC who holds it")


class PlotSecret(BaseModel):
    name: str = Field(
        ...,
        description="Short unique label, 2-6 words (e.g. 'The forged ledger'). "
        "Clues and NPCs refer to the secret by this label.",
    )
    truth: str = Field(
        ..., description="The hidden truth, stated plainly in one or two sentences"
    )
    key: bool = Field(
        ...,
        description="True if the party must uncover it to complete the main quest",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Names of secrets that must come out before this one can",
    )


class PlotClue(BaseModel):
    text: str = Field(
        ...,
        description="The concrete thing the party finds, sees or hears "
        "(e.g. 'Fresh ink on a page of the old ledger')",
    )
    reveals: str = Field(..., description="Name of the secret this clue uncovers")
    found_via: list[str] = Field(
        ...,
        description="Names of the locations, NPCs or items where or from whom the "
        "party can find this clue (at least one)",
    )
    points_to: list[str] = Field(
        default_factory=list,
        description="Names of locations or NPCs this clue sends the party to next",
    )


class GeneratedPlot(BaseModel):
    """The hidden plot and the world it plays out in, as named, linked lists."""

    locations: list[PlotLocation]
    factions: list[PlotFaction] = Field(default_factory=list)
    npcs: list[PlotNpc]
    items: list[PlotItem] = Field(default_factory=list)
    secrets: list[PlotSecret]
    clues: list[PlotClue]


# --- Size by scale ------------------------------------------------------------------------


@dataclass(frozen=True)
class PlotSize:
    key_secrets: str
    clues: str
    factions: str
    locations: str
    npcs: str


# Starting guesses, to tune after the evaluation. "any" uses heroic.
PLOT_SIZES: dict[str, PlotSize] = {
    "grounded": PlotSize("2", "about 8", "0-1", "4-5", "3-5"),
    "heroic": PlotSize("3", "about 12", "1-2", "5-7", "4-6"),
    "epic": PlotSize("4-5", "about 16", "2-3", "7-9", "6-8"),
}


def plot_size(scale: str) -> PlotSize:
    return PLOT_SIZES.get(scale, PLOT_SIZES["heroic"])


# --- Building the graph -------------------------------------------------------------------


def build_plot_graph(plot: GeneratedPlot) -> tuple[WorldGraph, list[str]]:
    """The scenario's graph, plus every problem found in it. No problems = playable.

    Problems are names that don't resolve, edges the ontology rejects, and
    failed scenario checks (three-clue rule, dependency loops, solvability).
    """
    builder = _Builder()
    builder.build(plot)
    graph = builder.graph
    problems = builder.problems + rules.scenario_problems(graph)
    return graph, list(dict.fromkeys(problems))


def normalize_name(name: str) -> str:
    """Lower case, no punctuation, no leading article, for matching names."""
    words = re.sub(r"[^\w]+", " ", name.casefold()).split()
    if words and words[0] in ("the", "a", "an"):
        words = words[1:]
    return " ".join(words)


def character_names(graph: WorldGraph) -> list[str]:
    """Names of the people, places and groups, so later scenarios can avoid them."""
    return [
        n.name
        for n in graph.nodes.values()
        if n.type in ("npc", "location", "faction") and n.id != PARTY_ID
    ]


class _Builder:
    def __init__(self) -> None:
        self.graph = WorldGraph()
        self.problems: list[str] = []
        self._by_name: dict[NodeType, dict[str, str]] = {}

    def build(self, plot: GeneratedPlot) -> None:
        self._add("hero", "The party", discovered_in_scene=0, node_id=PARTY_ID)
        for loc in plot.locations:
            self._add(
                "location", loc.name, description=loc.description, opening=loc.opening
            )
        for faction in plot.factions:
            self._add(
                "faction",
                faction.name,
                description=faction.description,
                hidden_note=faction.goal,
            )
        for npc in plot.npcs:
            self._add(
                "npc", npc.name, description=npc.description, hidden_note=npc.motive
            )
        for item in plot.items:
            self._add("item", item.name, description=item.description)
        for secret in plot.secrets:
            self._add(
                "secret",
                secret.name,
                description=secret.truth,
                key=secret.key,
                prefix="secret-",
            )
        clue_ids = [
            self._add("clue", clue.text, prefix="clue-", indexed=False)
            for clue in plot.clues
        ]

        openings = [n for n in self.graph.of_type("location") if n.opening]
        if len(openings) != 1:
            self.problems.append(
                f"exactly one location must be the opening, not {len(openings)}"
            )
            for extra in openings[1:]:  # keep the first, so the other checks still run
                extra.opening = False

        for loc in plot.locations:
            for other in loc.connected_to:
                self._relate(
                    ("location", loc.name), "connected_to", other, ("location",)
                )
        for faction in plot.factions:
            for rival in faction.rivals:
                self._relate(
                    ("faction", faction.name),
                    "attitude",
                    rival,
                    ("faction",),
                    "hostile",
                )
        for npc in plot.npcs:
            subject = ("npc", npc.name)
            self._relate(subject, "located_in", npc.location, ("location",))
            if npc.faction:
                self._relate(subject, "member_of", npc.faction, ("faction",))
            npc_id = self._id("npc", npc.name)
            if npc_id:
                self.graph.relate(npc_id, "attitude", PARTY_ID, value=npc.attitude)
                self.graph.set_status(npc_id, "alive", scene=0)
            for secret in npc.knows:
                self._relate(subject, "knows", secret, ("secret",))
        for item in plot.items:
            if item.held_by:
                self._relate(("item", item.name), "held_by", item.held_by, ("npc",))
            elif item.location:
                self._relate(
                    ("item", item.name), "located_in", item.location, ("location",)
                )
        for secret in plot.secrets:
            for prerequisite in secret.depends_on:
                self._relate(
                    ("secret", secret.name), "depends_on", prerequisite, ("secret",)
                )
        for clue, clue_id in zip(plot.clues, clue_ids, strict=True):
            self._relate_id(clue_id, clue.text, "reveals", clue.reveals, ("secret",))
            if not clue.found_via:
                self.problems.append(f'clue "{clue.text}" has nowhere to be found')
            for source in clue.found_via:
                self._relate_id(
                    clue_id, clue.text, "found_via", source, ("location", "npc", "item")
                )
            for target in clue.points_to:
                self._relate_id(
                    clue_id, clue.text, "points_to", target, ("location", "npc")
                )

    def _add(
        self,
        node_type: NodeType,
        name: str,
        *,
        node_id: str | None = None,
        prefix: str = "",
        indexed: bool = True,
        **fields,
    ) -> str:
        names = self._by_name.setdefault(node_type, {})
        key = normalize_name(name)
        if indexed and key in names:
            self.problems.append(f'two {node_type}s are called "{name}"')
            return names[key]
        node_id = node_id or self._unique_id(prefix + _slug(name))
        self.graph.add_node(
            Node(id=node_id, type=node_type, name=name.strip(), **fields)
        )
        if indexed:
            names[key] = node_id
        return node_id

    def _id(self, node_type: NodeType, name: str) -> str | None:
        return self._by_name.get(node_type, {}).get(normalize_name(name))

    def _resolve(self, name: str, types: tuple[NodeType, ...]) -> str | None:
        """The node a name refers to: an exact match first, then a unique partial one."""
        key = normalize_name(name)
        for node_type in types:
            if found := self._by_name.get(node_type, {}).get(key):
                return found
        partial = {
            node_id
            for node_type in types
            for other, node_id in self._by_name.get(node_type, {}).items()
            if key and (key in other or other in key)
        }
        return partial.pop() if len(partial) == 1 else None

    def _relate(
        self,
        subject: tuple[NodeType, str],
        relation: Relation,
        target: str,
        types: tuple[NodeType, ...],
        value: str | None = None,
    ) -> None:
        subject_id = self._id(*subject)
        if subject_id:
            self._relate_id(subject_id, subject[1], relation, target, types, value)

    def _relate_id(
        self,
        subject_id: str,
        subject_name: str,
        relation: Relation,
        target: str,
        types: tuple[NodeType, ...],
        value: str | None = None,
    ) -> None:
        target_id = self._resolve(target, types)
        if target_id is None:
            kinds = " or ".join(types)
            self.problems.append(
                f'"{subject_name}" {relation.replace("_", " ")} "{target}", '
                f"but there's no {kinds} with that name"
            )
            return
        if target_id == subject_id:
            return
        try:
            self.graph.relate(subject_id, relation, target_id, value=value)
        except GraphError as e:
            self.problems.append(str(e))

    def _unique_id(self, base: str) -> str:
        node_id, n = base, 2
        while node_id in self.graph.nodes:
            node_id, n = f"{base}-{n}", n + 1
        return node_id


def _slug(name: str, max_length: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return slug[:max_length].rstrip("-") or "node"


# --- A game's copy ------------------------------------------------------------------------


def start_game_graph(
    plot_graph: WorldGraph, hero_names: list[str], opening_scene: int = 1
) -> WorldGraph:
    """A fresh copy of a scenario's graph for one game, with its real heroes.

    Each hero takes over the party placeholder's facts (NPC attitudes) and starts
    at the opening location, which counts as discovered in the opening scene.
    """
    graph = plot_graph.model_copy(deep=True)
    opening = graph.opening_location()
    if opening is not None:
        opening.discovered_in_scene = opening_scene
    if not hero_names or PARTY_ID not in graph.nodes:
        return graph

    placeholder_facts = [
        f for f in graph.facts if PARTY_ID in (f.subject_id, f.object_id)
    ]
    graph.facts = [
        f for f in graph.facts if PARTY_ID not in (f.subject_id, f.object_id)
    ]
    del graph.nodes[PARTY_ID]

    for name in hero_names:
        hero_id = f"hero-{_slug(name)}"
        while hero_id in graph.nodes:
            hero_id += "-2"
        graph.add_node(Node(id=hero_id, type="hero", name=name, discovered_in_scene=0))
        for fact in placeholder_facts:
            subject = hero_id if fact.subject_id == PARTY_ID else fact.subject_id
            target = hero_id if fact.object_id == PARTY_ID else fact.object_id
            graph.add_fact(
                fact.model_copy(update={"subject_id": subject, "object_id": target})
            )
        if opening is not None:
            graph.relate(hero_id, "located_in", opening.id)
    return graph


# --- DM notes -----------------------------------------------------------------------------


def render_dm_notes(setting: str, main_quest: str, graph: WorldGraph) -> str:
    """The scenario's DM notes in markdown, rendered from the graph.

    Keeps the "## The Setting" heading first: prompts.setting_only relies on it
    to show players the setting without the spoilers that follow.
    """

    def name(node_id: str) -> str:
        return graph.nodes[node_id].name

    def names(ids: list[str]) -> str:
        return ", ".join(name(i) for i in ids)

    sections = [
        f"## The Setting\n\n{setting.strip()}",
        f"## Main Quest\n\n{main_quest.strip()}",
    ]

    secret_lines = [
        "Reveal a secret only once the party has found one of its clues and every "
        "secret it depends on is out. The main quest can only be completed once every "
        "key secret is revealed.",
        "",
    ]
    for i, secret in enumerate(_secrets_in_order(graph), 1):
        tags = ["key"] if secret.key else []
        prerequisites = graph.targets(secret.id, "depends_on")
        if prerequisites:
            tags.append("only after: " + names(prerequisites))
        tag = f" ({'; '.join(tags)})" if tags else ""
        secret_lines.append(f"{i}. **{secret.name}**{tag}: {secret.description}")
        knowers = graph.sources(secret.id, "knows")
        if knowers:
            secret_lines.append(f"   - Known by: {names(knowers)}")
        for clue_id in graph.sources(secret.id, "reveals"):
            where = names(graph.targets(clue_id, "found_via"))
            leads = graph.targets(clue_id, "points_to")
            lead = f"; points to {names(leads)}" if leads else ""
            secret_lines.append(f"   - Clue: {name(clue_id)} (found via {where}{lead})")
    sections.append("## Secrets and Clues\n\n" + "\n".join(secret_lines))

    npc_lines = []
    for npc in graph.of_type("npc"):
        facts = []
        if factions := graph.targets(npc.id, "member_of"):
            facts.append(f"member of {names(factions)}")
        if places := graph.targets(npc.id, "located_in"):
            facts.append(f"found at {names(places)}")
        attitudes = {f.value for f in graph.edges("attitude") if f.subject_id == npc.id}
        if len(attitudes) == 1:
            facts.append(f"{attitudes.pop()} toward the party")
        if items := graph.sources(npc.id, "held_by"):
            facts.append(f"carries {names(items)}")
        detail = f" ({'; '.join(facts)})" if facts else ""
        npc_lines.append(f"- **{npc.name}**{detail}: {npc.description}")
        if npc.hidden_note:
            npc_lines.append(f"  - Hidden: {npc.hidden_note}")
    sections.append("## Important NPCs\n\n" + "\n".join(npc_lines))

    if factions := graph.of_type("faction"):
        lines = []
        for faction in factions:
            rivals = [
                f.object_id
                for f in graph.edges("attitude")
                if f.subject_id == faction.id and f.value == "hostile" and f.object_id
            ]
            rival = f" (rivals: {names(rivals)})" if rivals else ""
            lines.append(f"- **{faction.name}**{rival}: {faction.description}")
            if faction.hidden_note:
                lines.append(f"  - Secret goal: {faction.hidden_note}")
        sections.append("## Factions\n\n" + "\n".join(lines))

    location_lines = []
    for loc in graph.of_type("location"):
        linked = sorted(rules.connected_locations(graph, loc.id), key=name)
        opening = " (the adventure starts here)" if loc.opening else ""
        route = f" Connected to: {names(linked)}." if linked else ""
        location_lines.append(f"- **{loc.name}**{opening}: {loc.description}{route}")
    sections.append("## Locations\n\n" + "\n".join(location_lines))

    if items := graph.of_type("item"):
        lines = []
        for item in items:
            where = graph.targets(item.id, "held_by") or graph.targets(
                item.id, "located_in"
            )
            place = f" ({names(where)})" if where else ""
            lines.append(f"- **{item.name}**{place}: {item.description}")
        sections.append("## Items\n\n" + "\n".join(lines))

    return "\n\n".join(sections) + "\n"


def _secrets_in_order(graph: WorldGraph) -> list[Node]:
    """Secrets with prerequisites first, key secrets before side secrets."""
    secrets = graph.of_type("secret")
    order = nx.DiGraph()
    order.add_nodes_from(s.id for s in secrets)
    for fact in graph.edges("depends_on"):
        if fact.object_id:
            order.add_edge(fact.object_id, fact.subject_id)
    position = {s.id: i for i, s in enumerate(secrets)}
    try:
        ids = list(
            nx.lexicographical_topological_sort(
                order, key=lambda i: (not graph.nodes[i].key, position[i])
            )
        )
    except nx.NetworkXUnfeasible:  # a dependency loop; already reported as a problem
        ids = [s.id for s in secrets]
    return [graph.nodes[str(i)] for i in ids]
