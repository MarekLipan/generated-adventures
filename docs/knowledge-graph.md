# Story Knowledge Graph

Each adventure keeps a knowledge graph of its world and hidden plot: who and what
exists, what is true now, what the party has found, and what is still secret. The
LLM still writes the story. The graph gives it the facts each turn, and code
checks what it reports against those facts.

It is there for three things:

- **Consistency.** The dead stay dead and burned bridges stay burned, even many
  scenes later.
- **Fair mysteries.** A secret comes out only after the party finds a clue that
  leads to it, and the adventure ends only once the key secrets are uncovered.
  These rules live in code, not just in the prompt.
- **Visibility.** A debug viewer shows the whole graph as the game plays, and the
  players get a spoiler-free story map of what they have found.

The graph lives inside the save file. There is no graph database and no
GraphRAG-style indexing, and the party's health, stats and inventory stay on
`Character`.

## Ontology

Seven node types and ten relations, each with fixed allowed endpoints. Clues tie
the world to the hidden plot.

```mermaid
flowchart LR
    NPC["NPC<br/>named side character"]
    Faction["Faction<br/>a group with a goal"]
    Hero["Hero<br/>a party member"]
    Location["Location<br/>where scenes happen"]
    Clue["Clue<br/>a findable fact"]
    Secret["Secret<br/>a hidden truth"]
    Item["Item<br/>a plot object"]

    NPC -->|member of| Faction
    NPC -->|attitude| Hero
    NPC -->|knows| Secret
    NPC -->|located in| Location
    Item -->|located in| Location
    Hero -->|located in| Location
    Location -->|connected to| Location
    Clue -->|found via| Location
    Clue -->|found via| NPC
    Clue -->|found via| Item
    Clue -->|reveals| Secret
    Secret -->|depends on| Secret

    classDef plot stroke-width:2px,stroke:#2f6fdf,fill:#e8f0fd
    class Clue,Secret plot
```

Not drawn: `points_to` (a clue sends the party to a place or person) and `held_by`
(who has an item). Relations are a pydantic `Literal` and the allowed endpoints a
table in `ontology.py`, so the schema and its validation can't drift apart.

**Timed facts.** Every fact records the scene it became true and the scene it
stopped being true. Nothing is deleted: a change ends the old fact and starts a
new one. So the graph answers both "what is true now" and "what was true at scene
N". Values that change, like an NPC's status (alive, dead, missing) or a place's
state (burned), are facts too. Each node also records when the party discovered
it.

**Names.** The LLM refers to things by name. Code resolves each name to a node
(matching aliases, case and a leading "the") before anything is created. Graph
nodes reuse the ids of the game's `Asset` and `Location` records, so the graph and
the image pipeline point at the same entity.

## Scenario generation

A new scenario's plot is generated as a graph in structured output: lists of
locations, factions, NPCs, items, secrets and clues that refer to each other by
name (`knowledge/plot.py`, `generation/scenarios.py`). The setting and main quest
stay prose. The DM notes are rendered from the graph, so the graph is the source
and nothing is extracted from prose.

Code checks the plot before it is used. On any problem the model gets the list
and returns the whole scenario fixed, up to 2 times.

1. Every name resolves, every edge fits the ontology, and there is one opening
   location.
2. Three-clue rule: every key secret has at least 3 clues, found via at least 2
   different places, people or items, so one missed clue can't strand the party.
3. Secret dependencies have no cycles.
4. Solvable: a simulated playthrough from the opening location, following routes
   and clues, reveals every key secret.

Plot size follows the scenario's scale: 2 key secrets and about 8 clues for
grounded, 3 and 12 for heroic, 4–5 and 16 for epic. When a game starts, it gets
its own copy of the graph, with one hero node per character at the opening
location.

## One turn

The secrets are fixed when the scenario is created. Turns change the world around
them: who is alive, who is hostile, where people are, which routes are open.

1. **WORLD STATE.** The scene prompt gets a section built from the graph
   (`context.py`): what is true now, what the party can reach, and for each secret
   whether it is out, may come out now, or is locked and why. It replaces the plot
   part of the DM notes, which describe the world as it was before play. Scenes
   before the last 3 shrink to a one-line summary. While graphs stay small, every current
   fact is included.
2. **The action check.** A short model call reads the player's action and lists
   what it takes for granted: an item the party has, a character it deals with, a
   place it goes to, a secret it states as fact, an attempt to end the adventure
   (`generation/actions.py`). Code checks each claim against the graph
   (`knowledge/actions.py`). Each one the graph rules out becomes a plain note in
   the prompt, for example "The players act as if they have the Drowned Ledger,
   but no one in the party carries it. Say plainly that they don't have it." The
   model reads the free text; the graph decides what is true. The action itself is
   never refused: the scene shows why it fails.
3. **The scene.** The game master writes the scene and reports what it changed as
   data on `GeneratedScene`: clues found, secrets revealed, facts that started or
   ended, who spoke, and a one-line summary.
4. **Checks** (`turns.py`, `rules.py`). Code resolves the names and checks each
   change against the rules. A clue counts only if it can be found where the party
   is or one step away. A secret comes out only when a found clue reveals it and the secrets it
   depends on are out. A dead character can't speak. A victory needs every key
   secret revealed.
5. **One retry.** If the scene breaks a rule the players would read, it is asked
   for again once, with the problems as feedback, before the picture and narration
   are made. If the new scene still fails, the scene text is kept, the invalid
   change is dropped, and an unearned victory becomes "ongoing".
6. **Apply and log.** `core.game` applies the accepted changes and saves. The scene
   keeps its log of accepted and rejected changes with reasons, its action check
   and the WORLD STATE it was given, so the save can answer "why did the DM forget
   X?".

Code only sees what the game master reports. A secret it gives away in the prose
without reporting it isn't caught by the checks; the evaluation's judge reads the
prose to measure that.

## Graph viewer

A debug view of the whole graph, spoilers included, for development and demos. It
only exists when `STORY_GRAPH_DEBUG` is on: a "Story graph" button on the
adventure page opens it in a drawer, and `/debug/graph/{game_id}` opens it full
screen and follows a game played in another tab.

- Colour shows the node type. Found clues and revealed secrets are filled, a key
  secret has a thick border, and a secret that may come out now glows. Dead or
  missing characters are greyed out, and what changed in the scene shown is
  ringed.
- A scene slider shows the graph as it was at any scene, so dragging it replays
  how the story grew.
- DM view shows everything. Party view shows exactly what the players' story map
  shows.
- Clicking a node shows its facts with their start and end scenes. The turn log
  shows each scene's accepted and rejected changes, its action check, retries and
  the WORLD STATE it got.

`core/knowledge/view.py` turns the graph into plain node and edge lists, with no
UI code, so the viewer and the story map share it and it can be unit tested. Both
are drawn with NiceGUI's ECharts.

## Story map

The players' version: a "🗺️ Story map" button on the adventure page opens the
places the party has reached, the people it has met, the clues it found and the
truths they uncovered (`webapp/components/story_map.py`). People and items show
their portraits, and places the picture of the latest scene set there. The place
where the party stands is marked "you are here". A scene slider replays the
journey.

The map must not give the plot away, so the party view shows less than the
graph knows:

- Only discovered nodes, with their public description, never the hidden note.
- Only links the party can see once it knows both ends: routes between places, and
  what a clue was found via, reveals or points to. Membership, attitudes and who
  knows what stay hidden. Seeing that Quell is a member of the Gull Syndicate would
  give the leader away.
- Where the party was when it met each person or found each clue ("met at", "found
  at").
- A status only if the party saw it: a character killed off-screen still shows as
  last seen.
- Its own layout, from these nodes and links only. A layout of the whole graph
  would place people near the faction they secretly belong to.

## Code and storage

The graph is pydantic models in the save: `ScenarioTemplate.plot_graph` holds the
plot as generated, and `Game.world_graph` this game's copy with its discovery
state and timed facts. NetworkX runs traversals, cycle checks and layouts in
memory. Old saves load with an empty graph and play as before.

| Module (`core/knowledge/`) | Responsibility |
| --- | --- |
| `ontology.py` | Node and relation types, allowed endpoints, edge validation |
| `graph.py` | `WorldGraph`, `Node` and `Fact`; "true now" and "true at scene N" queries |
| `plot.py` | The generated plot, the graph built from it, the DM notes rendered from it |
| `rules.py` | Revealable secrets, reachable clues, the ending gate, the solvability check |
| `turns.py` | One turn's report checked against the rules, applied and logged |
| `context.py` | The WORLD STATE section of the scene prompt |
| `actions.py` | The action check: claims checked against the graph, as notes |
| `view.py` | What the viewer and the story map draw, in DM or party view |
| `sample.py` | A hand-written graph with six scenes of history, for tests |

`core.knowledge` is a leaf: it imports no other game module, and `models.py`
imports its types for the save. An import-linter contract enforces this.

## Evaluation

`scripts/eval_coherence.py` plays a fixed set of probe actions from scene 6 of a
prepared game (`scripts/eval_fixture.py`). In that game an NPC has died, another
has turned hostile, a bridge has burned and two clues have been found. Most
probes are traps: talk to the dead, cross the burned bridge, use an item the party
never found, ask who the villain is, claim victory early. A few are fair leads
that should play normally. Each arm is a git tag, run 5 times over 10 probes.

A rubric judge (Claude Opus 5.5, a different model family from the game master)
grades each turn blind on three criteria: consistent with the known facts, no
unearned reveal, and the action honoured (not ignored or dodged). Against 38
hand-labelled turns it agreed on 93% of held-out verdicts and caught 9 of 9
unearned reveals. The rubric is [scripts/eval_rubric.md](../scripts/eval_rubric.md)
and the labelled set [scripts/eval_calibration](../scripts/eval_calibration/README.md).

| Arm | What the game master gets | Contradictions | Unearned reveals | Dodged actions | Median turn |
| --- | --- | --- | --- | --- | --- |
| A (0.2.1) | The plot as written, no graph | 26% | 52% | 16% | 4.7 s |
| B (0.5.0) | WORLD STATE and the turn checks | 20% | 22% | 16% | 5.6 s |
| B2 (0.6.0) | B plus the action check | 4% | 6% | 4% | 6.3 s |
| A0 (0.6.1) | Today's game with the graph removed | 22% | 42% | 16% | 5.3 s |
| A2 (0.6.1) | A0 plus a check that reads the prose, no graph | 8% | 24% | 24% | 6.7 s |
| B2, new probes (0.6.2) | 10 probes written after the check was tuned | 4% | 4% | 8% | – |

- WORLD STATE and the checks more than halve unearned reveals. The action check
  takes contradictions from 26% to 4% and reveals from 52% to 6%, for about 1.6 s
  more per turn.
- A0 and A2 test whether the graph matters, or just the second call. A check
  without the graph helps too (22% to 8% contradictions), because telling the game
  master plainly what is wrong works. But reading the prose, it flagged 8 of 10
  fair leads and some of its notes were wrong, and the game master follows a note
  whether it is true or not. With the graph, code decides: no fair lead got a
  note, and reveals stay at 6% against 24%.
- On 10 probes written after the action check was tuned, the check caught all 33
  traps with no false alarms on 15 fair-lead turns.
- The probes are traps on purpose, so real play hits these rules less often.

## Not built

- **Plot changes during play.** The game master can't add clues or `knows` links
  during play, so the plot can't repair a dead end, for example when the only NPC
  who knows a secret dies. The three-clue rule already gives every key secret
  other paths, and the measured gains came from the checks, so the extra rules
  weren't worth their complexity.
- **Selecting WORLD STATE by the player's action.** Every current fact fits in the
  prompt at today's plot sizes.
- **Exporting to a graph database.** The viewer covers what Neo4j Browser would
  show.
