# Story Knowledge Graph

Each adventure keeps a knowledge graph of its world and hidden plot: who and what
exists, what is true now, what the party has found, and what is still secret. The
LLM still writes the story. The graph gives it the facts each turn, and code
checks what it reports against them, so:

- the dead stay dead and burned bridges stay burned, many scenes later;
- a secret comes out only after the party finds a clue that leads to it;
- the adventure ends only once the key secrets are uncovered.

The graph is pydantic models inside the save file, with no graph database. The
checks don't depend on who writes the story: an agent in the game master's chair
(see [architecture](architecture.md)) is held to the same rules as the model.

## Ontology

Seven node types and ten relations, each with fixed allowed endpoints
(`ontology.py`). Clues tie the world to the hidden plot.

```mermaid
flowchart LR
    NPC["NPC"] -->|member of| Faction["Faction"]
    NPC -->|attitude| Hero["Hero"]
    NPC -->|knows| Secret["Secret"]
    NPC -->|located in| Location["Location"]
    Item["Item"] -->|located in| Location
    Hero -->|located in| Location
    Location -->|connected to| Location
    Clue["Clue"] -->|found via| Location
    Clue -->|found via| NPC
    Clue -->|found via| Item
    Clue -->|reveals| Secret
    Secret -->|depends on| Secret

    classDef plot stroke-width:2px,stroke:#2f6fdf,fill:#e8f0fd
    class Clue,Secret plot
```

Not drawn: `points_to` (a clue sends the party somewhere) and `held_by` (who has
an item).

Every relation and status is a timed fact: it records the scene it became true
and the scene it stopped. Nothing is deleted, so the graph answers both "what is
true now" and "what was true at scene N". Each node also records when the party
discovered it.

## Scenario generation

The scenario's plot is generated as structured data: locations, factions, NPCs,
items, secrets and clues that refer to each other by name (`plot.py`). Code
builds the graph from it and renders the DM notes from the graph. Before the plot
is used, code checks it, and on a problem the model fixes it, up to 2 times:

- every name resolves and every edge fits the ontology;
- every key secret has at least 3 clues, from at least 2 places, people or items;
- secrets don't depend on each other in a loop;
- a simulated playthrough from the opening location reveals every key secret.

## One turn

Secrets are fixed when the scenario is created. Turns change the world around
them.

1. **WORLD STATE.** The prompt gets what is true now, what the party can reach,
   and whether each secret is out, may come out now, or is locked (`context.py`).
   The game master also answers questions between scenes from it, saying only
   what the hero could perceive and never confirming a locked secret; the next
   scene keeps to those answers.
2. **Action check.** A short model call lists what the player's action takes for
   granted: an item, a character, a place, a secret, an ending. Code checks each
   claim against the graph, and each one that is false becomes a note in the
   prompt, for example "no one in the party carries the Drowned Ledger"
   (`actions.py`).
3. **Scene.** The model writes the scene and reports its changes as data: clues
   found, secrets revealed, deaths, attitudes, moves, who spoke, whether it ended.
   Before writing, it may roll its own dice (`dice.py`): `reaction_roll` for how a
   character reacts to the party, counting their attitude in the graph, and
   `hidden_check` for anything uncertain no hero rolls for. The model decides when
   to roll; code decides what the roll means, so an LLM's lean toward pleasing the
   players can't soften it.
4. **Checks.** Code checks the report against the rules (`turns.py`,
   `rules.py`). A clue counts only if it can be found at the party's location or
   one step away. A secret needs a found clue and its prerequisites. The party
   travels only along open routes. The dead don't speak. Victory needs every key
   secret.
5. **Retry.** If the scene breaks a rule the players would read, it is asked for
   again once with the problems. What still fails is dropped, and an early victory
   becomes "ongoing".
6. **Apply.** Accepted changes go into the graph. The scene keeps a log of what
   was accepted or rejected and why, for the viewer.

The rules are plain Python over the fact list, so they are deterministic and
unit-tested on a hand-written graph (`sample.py`). NetworkX finds dependency
loops, orders secrets in the DM notes and lays out the views.

Code only sees what the model reports: a secret given away in the prose without
being reported isn't caught.

## Views

`view.py` turns the graph at a given scene into node and edge lists for two
screens, both with a scene slider:

- **Graph viewer** (debug, when `STORY_GRAPH_DEBUG` is on): the whole graph,
  spoilers included, with each turn's log. `/debug/graph/{game_id}` opens it full
  screen.
- **Story map** (players): only what the party has seen for itself, with
  portraits and scene pictures (`webapp/components/story_map.py`). It hides
  hidden notes, memberships, attitudes, off-screen deaths and anything
  undiscovered, and lays out only what it shows, so the map never gives the plot
  away. AI companions and agents in heroes' seats read the same party view as
  text (`party_map_text`).

## Modules

| Module (`core/knowledge/`) | Responsibility |
| --- | --- |
| `ontology.py` | Node and relation types, allowed endpoints |
| `graph.py` | Nodes and timed facts; "true at scene N" queries |
| `plot.py` | The generated plot, the graph built from it, the DM notes |
| `rules.py` | Revealable secrets, reachable clues, the ending gate, solvability |
| `turns.py` | A turn's report checked, applied and logged |
| `context.py` | WORLD STATE for the scene prompt |
| `actions.py` | The action check |
| `dice.py` | What the game master's hidden checks and reaction rolls mean |
| `view.py` | What the graph viewer and the story map draw |

`core.knowledge` imports no other game module; an import-linter contract enforces
this. `scripts/eval_coherence.py` measures how consistent the game master is on
a prepared game, how often its answers to questions give a secret away, and
whether it rolls for what is uncertain.
