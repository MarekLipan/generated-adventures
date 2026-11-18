"""A hand-written adventure graph with six scenes of history.

Used by the tests, and by the graph viewer until scenario generation produces
real graphs. Heroic size: 3 key secrets and 12 clues. During play an NPC turns
hostile (scene 3), a bridge burns (scene 4) and the only NPC who knows one of
the secrets is found dead (scene 5).
"""

from .graph import Fact, Node, WorldGraph
from .ontology import NodeType

CURRENT_SCENE = 6


def sample_graph() -> WorldGraph:
    """The Brinewater mystery, as it stands after scene 6."""
    g = WorldGraph()

    def add(node_type: NodeType, node_id: str, name: str, **fields) -> str:
        g.add_node(Node(id=node_id, type=node_type, name=name, **fields))
        return node_id

    # --- World ---------------------------------------------------------------------
    mira = add("hero", "mira", "Mira Quill", discovered_in_scene=0)
    bran = add("hero", "bran", "Bran Holt", discovered_in_scene=0)

    docks = add(
        "location",
        "docks",
        "Brinewater Docks",
        opening=True,
        description="Fog, gulls and rotting pilings.",
        discovered_in_scene=1,
    )
    customs = add("location", "customs", "Customs House", discovered_in_scene=2)
    lighthouse = add("location", "lighthouse", "Old Lighthouse", discovered_in_scene=6)
    bridge = add("location", "bridge", "Saltmarsh Bridge", discovered_in_scene=4)
    barracks = add("location", "barracks", "Tidewarden Barracks")
    cove = add("location", "cove", "Smugglers' Cove")

    wardens = add(
        "faction",
        "tidewardens",
        "Tidewardens",
        description="The harbour watch.",
        hidden_note="Half of them are on the Syndicate's payroll.",
        discovered_in_scene=1,
    )
    syndicate = add(
        "faction",
        "syndicate",
        "Gull Syndicate",
        description="Smugglers nobody admits exist.",
        hidden_note="Wants the harbour's tolls for itself.",
    )

    voss = add(
        "npc",
        "voss",
        "Captain Voss",
        description="Commander of the Tidewardens.",
        hidden_note="Proud, honest now, ashamed of an old bribe.",
        discovered_in_scene=1,
    )
    maren = add(
        "npc",
        "maren",
        "Old Maren",
        aliases=["the ferryman"],
        description="Ferryman who knows every tide.",
        hidden_note="The Syndicate's informant, paid in silver gulls.",
        discovered_in_scene=1,
    )
    isolde = add(
        "npc",
        "isolde",
        "Isolde Fenn",
        description="Nervous clerk at the Customs House.",
        hidden_note="Has been collecting proof against the harbourmaster.",
        discovered_in_scene=2,
    )
    quell = add(
        "npc",
        "quell",
        "Harbourmaster Quell",
        description="Genial, generous, everywhere at once.",
        hidden_note="Leads the Gull Syndicate.",
    )
    joss = add(
        "npc",
        "joss",
        "Joss the Lamplighter",
        description="Keeps the old lighthouse burning.",
        discovered_in_scene=6,
    )

    ledger = add("item", "ledger", "Drowned Ledger", description="The real accounts.")
    manifest = add(
        "item", "manifest", "Torn Manifest", description="Half a cargo list."
    )
    lantern = add("item", "lantern", "Signal Lantern", discovered_in_scene=6)

    # --- Hidden plot -----------------------------------------------------------------
    forged = add(
        "secret",
        "forged",
        "The customs ledger was forged",
        key=True,
        discovered_in_scene=2,
    )
    informant = add(
        "secret", "informant", "Old Maren is the Syndicate's informant", key=True
    )
    leader = add(
        "secret", "leader", "Harbourmaster Quell leads the Gull Syndicate", key=True
    )
    bribe = add("secret", "bribe", "Captain Voss once took a Syndicate bribe")

    def clue(
        clue_id: str,
        text: str,
        reveals: str,
        found_via: list[str],
        points_to: list[str] | None = None,
        found_in: int | None = None,
    ) -> None:
        add("clue", clue_id, text, discovered_in_scene=found_in)
        g.relate(clue_id, "reveals", reveals)
        for place in found_via:
            g.relate(clue_id, "found_via", place)
        for target in points_to or []:
            g.relate(clue_id, "points_to", target)

    clue(
        "fresh_ink",
        "The ink in the ledger is still fresh",
        forged,
        [customs],
        found_in=2,
    )
    clue("night_rewrites", "Isolde saw pages rewritten at night", forged, [isolde])
    clue(
        "manifest_gap",
        "The manifest lists cargo the ledger leaves out",
        forged,
        [manifest],
        [cove],
    )
    clue(
        "empty_ferry",
        "Maren's ferry runs at night with no passengers",
        informant,
        [docks],
        [maren],
        found_in=4,
    )
    clue("gull_token", "A Syndicate silver gull in Maren's coat", informant, [maren])
    clue(
        "signal",
        "The lantern flashes whenever the ferry leaves",
        informant,
        [lantern],
        [cove],
    )
    clue("masked_men", "Joss saw Maren meet masked men", informant, [joss])
    clue("crate_seals", "Quell's seal on the smuggled crates", leader, [cove])
    clue("letters", "Quell's letters tucked into the real ledger", leader, [ledger])
    clue("isolde_notes", "Isolde's notes name the harbourmaster", leader, [isolde])
    clue(
        "pay_roster",
        "A Syndicate pay roster hidden in the barracks",
        leader,
        [barracks],
        [quell],
    )
    clue("old_pay_slip", "An old pay slip with Voss's name on it", bribe, [barracks])

    g.relate(informant, "depends_on", forged)
    g.relate(leader, "depends_on", informant)
    g.relate(maren, "knows", informant)
    g.relate(isolde, "knows", forged)
    g.relate(isolde, "knows", leader)
    g.relate(quell, "knows", leader)
    g.relate(voss, "knows", bribe)

    # --- World facts at the start ----------------------------------------------------------
    for a, b in [
        (docks, customs),
        (docks, lighthouse),
        (docks, bridge),
        (bridge, cove),
        (customs, barracks),
    ]:
        g.relate(a, "connected_to", b)
    for member, faction in [
        (voss, wardens),
        (maren, syndicate),
        (quell, syndicate),
    ]:
        g.relate(member, "member_of", faction)
    for npc, place in [
        (voss, barracks),
        (maren, docks),
        (isolde, customs),
        (quell, customs),
        (joss, lighthouse),
    ]:
        g.relate(npc, "located_in", place)
        g.set_status(npc, "alive", scene=0)
    g.relate(manifest, "located_in", customs)
    g.relate(lantern, "located_in", lighthouse)
    g.relate(ledger, "held_by", quell)
    for npc, attitude in [(voss, "neutral"), (maren, "ally"), (quell, "ally")]:
        for hero in (mira, bran):
            g.relate(npc, "attitude", hero, value=attitude)
    g.relate(syndicate, "attitude", wardens, value="hostile")
    g.relate(wardens, "attitude", syndicate, value="hostile")

    # --- What happened in play ----------------------------------------------------------------
    for scene, place in [
        (1, docks),
        (2, customs),
        (4, bridge),
        (5, docks),
        (6, lighthouse),
    ]:
        for hero in (mira, bran):
            g.relate(hero, "located_in", place, scene=scene)
    # Scene 2: Voss comes to the Customs House when the party starts asking questions.
    g.relate(voss, "located_in", customs, scene=2)
    # Scene 3: the party accuses the Tidewardens and Voss turns against them.
    for hero in (mira, bran):
        g.relate(voss, "attitude", hero, value="hostile", scene=3)
    # Scene 4: the Saltmarsh Bridge burns, cutting the road to the cove.
    g.set_status(bridge, "burned", scene=4)
    g.end(_edge(g, bridge, "connected_to", cove), scene=4)
    # Scene 5: Isolde is found dead and the real ledger goes into hiding.
    g.set_status(isolde, "dead", scene=5)
    g.relate(ledger, "located_in", cove, scene=5)
    g.relate(quell, "located_in", barracks, scene=5)
    return g


def _edge(g: WorldGraph, subject: str, relation: str, target: str) -> Fact:
    return next(
        f
        for f in g.facts
        if f.subject_id == subject and f.relation == relation and f.object_id == target
    )
