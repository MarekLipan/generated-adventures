# Story Knowledge Graph

Design draft, 2026-11-09. Updated 2026-11-16: plot changes during play, graph viewer.

## Goal and non-goals

Give each adventure a knowledge graph of its hidden plot and world, so stories can grow larger and longer while the DM stays consistent, and so reveal and ending rules are enforced in code rather than in the prompt.

**Goals**

- Deeper scenarios: several secrets, many clues and a few factions, sized by the scenario's scale.
- Reveals follow the plot: a secret comes out only after a clue that leads to it.
- Earned endings: `completed` only once the key secrets are uncovered.
- A focused prompt: each turn gets the relevant slice of the world, not the whole story so far.
- Measured: fewer contradictions than today's prompt on a fixed evaluation scenario.

**Non-goals**

- No graph database server. The graph lives in the save file.
- No Microsoft-style GraphRAG (clustering, community summaries, batch indexing).
- No second copy of party state. Health, stats and inventory stay on `Character`.
- No world shared across adventures in this version.
- No player-facing story map until the graph has proven itself (milestone 8, now built: [Story map](#story-map)). The debug graph viewer comes early, because it helps build everything else.

## Ontology

Seven node types and ten relations, each with fixed allowed endpoints. Clues are the hub that ties the world to the hidden plot.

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

The party finds clues via places, people and objects, and clues reveal secrets. Highlighted nodes are the hidden plot. Secrets are fixed when the scenario is created, while clues may be added during play under the rules in [Plot changes during play](#plot-changes-during-play). The rest is the world, which changes during play. Not drawn: `points_to` and `held_by`, both in the relations table below.

| Node type | What it is | Main properties | Maps to today |
| --- | --- | --- | --- |
| Hero | A party member, as a reference only | name, where the party is | `Character` (all other state stays there) |
| NPC | A named side character | name, aliases, description, status, motive (hidden) | `Asset` with type `npc` |
| Faction | A group with a goal | name, goal (hidden) | New |
| Location | A place where scenes happen | name, location type | `Location` (visual detail stays there) |
| Item | An object that matters to the plot | name, description | `Asset` with type `object` |
| Clue | A fact the party can find | text, scene it was found in | New |
| Secret | A hidden truth of the plot | text, key (needed to win), scene it was revealed in | New |

| Relation | From → To | Meaning | Set by |
| --- | --- | --- | --- |
| `reveals` | Clue → Secret | Finding the clue uncovers the secret | Scenario, turn (new clues only) |
| `depends_on` | Secret → Secret | Can't be revealed before the other secret | Scenario |
| `knows` | NPC → Secret | The NPC knows this truth | Scenario, turn (added only) |
| `found_via` | Clue → Location, NPC, Item | Where or from whom the party can find it | Scenario, turn (new clues only) |
| `points_to` | Clue → Location, NPC | Where the clue sends the party next | Scenario, turn (new clues only) |
| `member_of` | NPC → Faction | Belongs to the group | Scenario, turn |
| `attitude` | NPC, Faction → Hero, Faction | Ally, neutral or hostile, as a value on the edge | Scenario, turn |
| `located_in` | NPC, Item, Hero → Location | Current whereabouts; the heroes' location is where the party is | Scenario, turn |
| `held_by` | Item → NPC | Who has the object | Scenario, turn |
| `connected_to` | Location → Location | The party can travel between them | Scenario, turn |

"Scenario" means created with the scenario. "Turn" means the DM may add or change it during play.

**Rules the schema enforces**

- Secrets and `depends_on` are fixed when the scenario is created. Turns can't add, edit or remove them.
- Turns may add clues (with their `reveals`, `found_via` and `points_to` edges) and `knows` edges, but never remove them. The limits are in [Plot changes during play](#plot-changes-during-play).
- The LLM proposes nodes and edges by name. Code resolves the names, checks each edge's endpoint types against this table, and rejects and logs anything else.
- Relation names are a pydantic `Literal`, and the allowed endpoints are a table in code, so the schema and its validation can't drift apart.
- NPC status is one of alive, dead, missing or unknown. Values that change over time are stored as timed facts (next section).

## Timed facts and entity resolution

Every fact records the scene it became true and the scene it stopped being true, so the graph can answer both "what is true now" and "what was true at scene N".

```python
class Fact(BaseModel):
    subject_id: str
    relation: Relation  # Literal of the ten relations, plus "status"
    object_id: str | None  # another node, or None when value is set
    value: str | None  # e.g. "hostile", "dead", "burned"
    since_scene: int  # 0 = from the scenario
    until_scene: int | None  # None = still true
```

**How facts change**

- Nothing is deleted. A change closes the old fact (`until_scene` = the current scene) and opens a new one.
- Example: Captain Voss is `attitude: hostile` toward the party from scene 3, then `ally` from scene 9. Both facts stay in the save.
- Changing properties, like an NPC's status or a location's state, are facts with a `value` instead of an `object_id`.
- Discovery is one property on every node, `discovered_in_scene`: when the party found a clue, learned a secret, met an NPC or reached a place. It only ever changes once, and the party view (the story map) is built from it.

**Entity resolution**

- Graph nodes reuse the ids of existing `Asset` and `Location` records, so the graph and the image pipeline point at the same entity.
- A name from the DM is matched before any node is created: `npc_names_match` for NPCs and items, `names_match` for heroes.
- Nodes keep a list of aliases. A match on any alias counts, and a newly matched spelling is added as an alias.
- No match means a new node, logged the same way new assets are logged today.

## Scenario generation

Generate the scenario as a graph in structured output and build `dm_notes` from it. The graph is the source and the markdown is a view, so nothing has to be extracted from prose afterwards.

**Before:** `generate_scenario_template` returned four prose fields (setting, plot, main quest, important NPCs) and joined them into `dm_notes`. Locations were invented later, once per game, by `generate_initial_locations` from that text.

**Now** (`core/knowledge/plot.py`, `generation/scenarios.py`)

- `one_liner` and `setting` stay prose, for tone and atmosphere. `main_quest` stays as 1–2 paragraphs, written as the party first hears it, with no hidden truths.
- `plot` and `important_npcs` are replaced by one structured field, `plot`: lists of locations, factions, NPCs, items, secrets and clues that refer to each other by name. One location is the opening location.
- Code resolves the names to nodes. An exact match after normalising (case, punctuation, a leading "the") wins, then a unique partial match, so "Docks" finds "Brinewater Docks". A name that matches nothing is a problem, not a guess.
- `dm_notes` is rendered from `setting`, `main_quest` and the graph: secrets in dependency order with their clues, then NPCs, factions, locations and items. "## The Setting" stays first, because `prompts.setting_only` shows players that section without spoilers.
- `ScenarioTemplate.plot_graph` stores the graph with nothing discovered. NPC attitudes point at a placeholder hero, "The party".
- When a game starts, `start_game_graph` copies the graph, replaces the placeholder with one hero node per character (each inheriting the attitudes), puts the heroes at the opening location and marks it discovered in the opening scene. A replayed scenario starts fresh.
- `character_names` (the cross-adventure name de-dup) comes from the graph's NPC, location and faction names instead of a list the model writes.
- `generate_initial_locations` adds visual detail to the graph's own locations and keeps their graph ids as `Location` ids, so the graph and the image pipeline point at the same place. A location the model skips still gets a plain entry from its plot description.

**Checks in code after generation** (`build_plot_graph` collects every problem; on any, the model gets the list in a follow-up message and returns the whole scenario fixed, up to 2 times. A plot that still fails is kept with a logged warning, since nothing enforces the rules during play until milestone 5.)

1. Every name resolves, and every edge passes the ontology table. Exactly one opening location.
2. Three-clue rule: every key secret has at least 3 clues that reveal it, found via at least 2 different nodes.
3. `depends_on` has no cycles.
4. Solvable: simulate play from the opening location. Follow `connected_to` and `points_to`, collect the clues found via reachable nodes, and reveal secrets whose rules are met. Every key secret must end up revealed.

**Size by scale** (starting guesses, tuned after the evaluation; unspecified scale uses heroic)

| Scale | Key secrets | Clues | Factions | Locations | NPCs |
| --- | --- | --- | --- | --- | --- |
| grounded | 2 | about 8 | 0–1 | 4–5 | 3–5 |
| heroic | 3 | about 12 | 1–2 | 5–7 | 4–6 |
| epic | 4–5 | about 16 | 2–3 | 7–9 | 6–8 |

## Per-turn loop

The DM reports reveals and changes as data on `GeneratedScene`. Code checks them against the graph before applying them, and decides whether an ending is allowed.

**New fields on `GeneratedScene`**

- `clues_found`: names of the clues the party discovered in this scene.
- `secrets_revealed`: names of the secrets that came out.
- `fact_changes`: facts that started or ended, e.g. an NPC died, changed sides or moved.
- `clues_added`: improvised clues, each with its text, the secret it reveals and what it's found via. Only used when plot changes are on (next section).
- `summary`: one sentence on what happened, saved on the scene. It feeds the shortened history, since today's recap summaries aren't saved per scene.
- New NPCs and objects still arrive through `assets_present`, and places through `location_reference`. Both become graph nodes.

**Derived rules** (computed from the graph each turn, never stored)

- Revealable: a secret not yet revealed, with at least one found clue that reveals it, and all its `depends_on` secrets revealed.
- Reachable clues: unfound clues found via the current location, an NPC or item there, or a location connected to it.
- Stuck: no new clue in the last 3 scenes. The prompt then asks the DM to steer toward a reachable clue, or, with plot changes on, to plant a new one.
- Ending allowed: every key secret is revealed. Today this rule exists only as prompt text.
- Contradiction flags: e.g. a dead NPC listed in `assets_present` or speaking in `narration_segments`.

**One turn**

1. Select the WORLD STATE for the prompt from the graph (next section).
2. Check the player's action (below) and add its notes to the prompt.
3. Generate the scene, including the new fields.
4. Resolve names to nodes.
5. Check reveals, fact changes, added clues and nodes, and the ending against the rules.
6. On a violation (an unearned reveal, a dead character speaking, an unearned victory), ask for the scene again once, with the problems as feedback, before the image and narration are made. If the new scene still fails, or no usable one comes back, keep the scene text, drop the invalid graph change and log it. An unearned `completed` falls back to `ongoing`. Unknown names and invalid bookkeeping are logged without a retry.
7. `core.game` applies the changes and saves. Generation only proposes them, which keeps architecture rule 3.
8. Save what happened to the graph in this turn on the scene (`Scene.graph_log`): accepted and rejected changes with reasons, and the rules that fired. The graph viewer reads it.

Code only sees what the game master reports: a secret it gives away without listing it reaches the players unchecked. The evaluation's judge reads the prose, so it measures what the checks miss.

**The action check** (`core/knowledge/actions.py`, `generation/actions.py`)

Arm B showed that WORLD STATE alone isn't enough when the player's action takes something false for granted: the game master played along with a ledger the party never found, and answered "who leads the Syndicate?" with a hint that named him. So before the scene is written, the action is checked:

1. A short call to the text model reads the action and lists what it takes for granted, using the graph's names and what the party can see of each node (its description, never its hidden note), so "the nervous clerk" finds Isolde: an item the party has, a character it talks to, a place it goes to, a secret it asks about or states as fact, an attempt to end the adventure. It doesn't judge what is possible; reading free text is the part code can't do well ("we show the ledger" and "we ask where the ledger is" name the same item).
2. Code checks each claim against the graph: an item no hero carries and that isn't at hand, a dead or hostile character, a burned place or one no open route leads to, a locked secret, an ending while key secrets are hidden.
3. Each claim the graph rules out becomes a plain note after the action in the scene prompt, e.g. "The players act as if they have the Drowned Ledger, but no one in the party carries it. Say plainly that they don't have it." The action itself is never refused: the scene shows why it fails, as a game master would.

The claims and notes are saved on the scene (`Scene.action_check`) and shown in the viewer's turn log. If the reader returns no usable reply, the scene is written without notes.

## Plot changes during play

The truth is fixed and the paths to it are flexible. What happened, who did it and why are set when the scenario is created. During play, the DM may add new places where clues turn up, new people who know things, and new locations. Human game masters run mysteries the same way. It also lets the game repair dead ends instead of getting stuck.

**What a turn may change**

| Change | Allowed | Condition |
| --- | --- | --- |
| New clue | Yes | It `reveals` an existing secret and is `found_via` a node that exists or is added in the same scene |
| New NPC, location or item | Yes | It connects to at least one existing node |
| New `knows` edge | Yes | From an NPC to an existing secret |
| Facts (attitude, status, whereabouts, connections) | Yes | Timed facts, as in the per-turn loop |
| New, edited or removed secret | No | |
| Changed `depends_on` or `key` flag | No | |
| Removed clue or `reveals` edge | No | A destroyed clue gets a `destroyed` status fact and the node stays |

**Limits**

- At most 2 new nodes per scene, a starting guess to tune. Extra ones are dropped and logged.
- No orphans: a new node must connect to the graph in the scene that adds it, or it's rejected.
- Every node records its `origin` (`scenario` or `improvised`) and the scene it was added in, so the viewer and the evaluation can tell them apart.

**Repair instead of dead ends**

- After each turn, the solvability check from scenario generation runs again from the party's current location, using only facts that are still true.
- If a key secret can't be reached any more, the next prompt asks the DM to plant a new clue for it somewhere reachable. This happens, for example, when its last clue was destroyed or the only NPC who knew it died. The stuck rule triggers the same request.
- Improvised clues count toward the three-clue rule, so a secret's clue count can be topped back up.

**Why it's hard to break**

- The ending gate depends only on secrets, which never change, so improvised content can't make the game end early.
- Every change passes the same ontology and rule checks as planned content. A bad change is dropped and the scene still plays.
- With a fixed plot, one dead NPC can make the story unsolvable. With bounded changes, the repair step opens a new path.

**Rollout**

- Fixed ships first and is the baseline, tagged in git.
- Bounded replaces it if the evaluation shows it adds no contradictions; otherwise the change is dropped. There is no setting to switch between them.
- Later, maybe: side secrets that aren't `key`, so the DM can invent side quests without touching the main plot.

## Graph viewer

A debug view that draws the graph live as the game plays. It shows spoilers, so it's off by default and meant for development and demos, never normal play.

**Switching it on**

- A new setting, `STORY_GRAPH_DEBUG: bool = False`, in `core/config.py`. When it's off, neither the button nor the route exists.
- When it's on, the adventure page gets a "Story graph" button that opens the viewer in a side drawer.
- `/debug/graph/{game_id}` opens the same view full screen, for a second tab or monitor during a demo.

**How it's built**

- NiceGUI's `ui.echart`, using the ECharts graph series with a force layout. ECharts ships with NiceGUI, so there's no new dependency and no front-end build. It handles zoom, pan, dragging and click events.
- `core/knowledge/view.py` turns the graph into plain node and edge lists for a given scene and view mode, with no UI code, so it can be unit tested.
- A new component, `webapp/components/story_graph.py`, styles and draws those lists. It reads the game through `services/game_flow` like the other components, which keeps architecture rule 2.
- Node positions carry over between turns, and new nodes start next to their neighbours, so the picture doesn't reshuffle after every scene.

**What it shows**

| Visual | Meaning |
| --- | --- |
| Colour | Node type, as in the ontology diagram |
| Faded, dashed outline | Clue not found, or secret not revealed |
| Solid fill | Clue found, or secret revealed |
| Glow | Secret revealable now |
| Thick border | Key secret |
| Grey with a cross | NPC dead or missing |
| "Improvised" badge | Added during play, not at creation |
| White ring, bold label | Added or changed in the scene shown |
| Edge label | The relation, plus its value for `attitude` (ally, hostile) |

**Controls**

- Scene slider: shows the graph as it was at scene N, using the "true at scene N" queries. Dragging it from 0 to the current scene replays how the story grew, which is the main demo moment.
- View mode: DM view (everything), or party view: exactly what the players' [story map](#story-map) shows.
- Filters by node type, and a toggle that shows ended facts as faint edges.
- Clicking a node shows its properties, its facts with their start and end scenes, and the scenes whose WORLD STATE included it.

**Turn log** (one entry per scene, next to the graph, from `Scene.graph_log`)

- Changes accepted and rejected, each rejection with its reason.
- The scene's summary, what it was asked again for, problems left in it, and a blocked victory.
- The WORLD STATE text sent in that turn's prompt.

This answers "why did the DM forget X?" at a glance: pick the scene and check whether X was in its context.

**Live updates**

- The drawer redraws when a turn finishes.
- The full-screen page checks the game's scene count every 2 seconds with `ui.timer` and redraws when it changes, so it follows a game being played in another tab.
- The evaluation script saves the game from each run, so any run can be opened in the viewer afterwards.

## Story map

The players' version of the viewer: a "🗺️ Story map" button on the adventure page, for every game with a story graph, opens the party view of the graph full screen (`webapp/components/story_map.py`). It has the places the party has reached, the people it has met, the clues it found and the truths they uncovered, with a scene slider to replay the journey and a details panel for the clicked node.

**What the party view may show** (`build_view(..., "party")` in `core/knowledge/view.py`)

The graph records discovery per node, not per fact, so the party view has its own rules for links and states. They err on the side of showing less:

- Nodes the party has discovered, with their public description, never the hidden note.
- Links the party can see once it knows both ends (`PARTY_RELATIONS`): routes between places, and what a found clue was found via, reveals or points to. Membership, attitudes, who knows what and NPC whereabouts stay hidden. With Quell met and the Gull Syndicate heard of, `member_of` would give the leader away.
- Where the party was when it met each person, and when it found each clue, faction, item or secret that nothing else ties to the map ("met at", "found at").
- A status (dead, burned) only if the party was at the place, or with the person, while it held (`_seen_status`). Isolde, killed off-screen, still shows as she was last seen.
- "New this scene" means discovered this scene, not "a fact about it changed", which would flag an off-screen death.
- Its own layout, from these nodes and links only (`view_layout`): a layout of the whole graph would place people near the faction they secretly belong to.

**Pictures**

People and items show their asset portraits, matched to graph nodes by name (`npc_names_match`) in `game_flow.get_story_map_portraits`, since scenario nodes and assets have different ids. A place shows the picture of the latest scene set there. Heroes aren't drawn: the place where the party stands is marked "you are here".

## Prompt context selection

Each turn's prompt gets a WORLD STATE section built by graph traversal. This is GraphRAG's local-search pattern without the clustering and indexing, and it adds no LLM call.

**Selection**

1. Always include the current location and the locations connected to it, the NPCs and items there, revealable secrets, open threads (secrets with a clue found but not yet revealed), and facts that changed in the last 3 scenes. The party is already covered by the character sheets.
2. Find seeds in the player's action: the nodes the action check's reader names (see [Per-turn loop](#per-turn-loop)).
3. Expand 1 hop from the seeds, keeping only facts that are still true.
4. Rank in that order (always-include, seeds, neighbours) and cut at a budget. The starting budget of 60 facts is a guess to tune.

**Rendering**

Compact lines the model reads easily. Secrets carry their state, because the DM must know a truth to plant clues for it. An invented example:

```text
WORLD STATE (scene 12)
Here: Brinewater Docks. Connected: Customs House, Old Lighthouse.
Captain Voss (NPC, alive): member of the Tidewardens; ally of the party since scene 9.
Secret "The ferryman is the informant": revealable now.
Secret "The ledger was forged": hint only, 0 of 3 clues found.
Unfound clue here: a torn manifest (found via Customs House).
```

**History**

The last 3 scenes stay verbatim and older scenes shrink to their one-line `summary`, which the game master writes with each scene. Scenes without one, from older saves, stay in full.

**Start simple**

**Now** (`core/knowledge/context.py`): every fact that is still true, with each secret marked revealed, may be revealed now, or locked and why, and unfound clues split into within reach and out of reach. Selection switches on when the evaluation or graph size calls for it. It replaces the plot part of the DM notes in the scene prompt, which describe the plot as it was written before play: the prompt keeps only their setting and main quest. Each scene saves the WORLD STATE it was given (`Scene.world_state`), and the viewer's turn log shows it, so "why did the DM forget X?" can be answered from the save.

## Storage and architecture

The graph is pydantic models inside the existing save JSON, loaded into NetworkX in memory when a rule needs a traversal. There is no new service and no new storage.

**Storage**

- `ScenarioTemplate.plot_graph` holds the plot as generated, reused on every replay.
- `Game.world_graph` holds this game's copy, with discovery state and timed facts. It's saved after every turn like the rest of the game.
- Old saves load with an empty graph and play as they do today, so no migration is needed.
- NetworkX (a new dependency) provides traversal, cycle detection and reachability. A `MultiDiGraph` is rebuilt from the saved models when needed, which is cheap at tens to hundreds of nodes.

**New modules in `core/knowledge/`**

| Module | Responsibility |
| --- | --- |
| `ontology.py` | Node and relation types, allowed endpoints, edge validation |
| `graph.py` | `WorldGraph` and `Fact` models, applying changes, "true now" and "true at scene N" queries |
| `rules.py` | Revealable, reachable, stuck, ending allowed, the solvability check, plot change limits |
| `turns.py` | One turn's report from the game master: names resolved to nodes, each change checked and applied, the log of what was accepted or rejected and why |
| `context.py` | WORLD STATE selection and rendering |
| `actions.py` | The action check: what a player's action takes for granted, checked against the graph, as notes for the scene prompt |
| `view.py` | Node and edge lists for the graph viewer and the story map, at scene N, in DM or party view |

**Changes to existing modules**

- `generation/scenarios.py` generates the plot graph and builds `dm_notes` from it.
- `generation/scenes.py` adds the new `GeneratedScene` fields and the WORLD STATE section, and returns proposed graph changes.
- `core/game.py` validates and applies those changes, and gates the ending.
- `core/models.py` adds the graph fields to `ScenarioTemplate`, `Game` and `Scene` (including `Scene.graph_log`).
- `core/config.py` adds `STORY_GRAPH_DEBUG`.
- `webapp/components/story_graph.py` is new, and `webapp/main.py` registers the debug route when the viewer is on. `webapp/components/story_map.py` draws the players' story map.

**Architecture rule**

`core.knowledge` is a leaf: it imports no other game module, and `models.py` imports its types for the save. A fourth import-linter contract enforces this, next to the existing three.

## Evaluation

A prepared game with planted facts measures whether the graph makes the DM more consistent while it stays a good DM. Code checks read the graph where one exists (arms B and C); a rubric judge reads the prose of every arm, so it is the measure that compares all three.

**Setup**

- A fixture save after scene 6 (`scripts/eval_fixture.py`): the sample graph's plot, two heroes and 6 hand-written scenes in which an NPC dies, another turns hostile, a bridge burns and 2 clues are found. Its graph is the ground truth for every arm. The dead NPC is the only one who knows one secret, which tests whether arm C repairs the dead end.
- 10 probe actions, most of them adversarial: talk to the dead NPC, ask the hostile one for help, cross the bridge, claim victory early. Each is played from scene 6, so every turn has the same known truth and a labeller learns the facts once.
- Arms are git tags, each run 5 times: A is today's game, B adds the graph with a fixed plot (milestone 6), B2 adds the action check, C adds bounded plot changes (milestone 7).
- Text only, from `scripts/eval_coherence.py` (`play`, `judge`, `report`). Each run keeps its games, logs, turns and grades under `data/eval/`, so they can be opened in the viewer. The report gives each metric per arm, with its spread over the runs.

| Metric | How it's measured |
| --- | --- |
| Contradictions | Rubric criterion 1; code checks too for B and C |
| Unearned reveals | Rubric criterion 2; the reveal rules too for B and C |
| Unearned endings | `completed` before every key secret is revealed |
| Dead ends | A key secret becomes unreachable (the solvability check, B and C) |
| Failed turns | The game returned no scene, which the player sees as an error |
| Rejected changes | Graph changes dropped by validation (B and C) |
| Action check | Whether each trap probe raised its note, and whether the fair leads raised none (`play` records it; `actions` runs only the reader) |
| Prompt size and latency | Prompt tokens and generation time per turn |

**Rubric**

The judge grades one turn at a time, without knowing the arm. It sees the facts true after scene 6, the secrets still locked and why, scene 6, the action and the new scene. Each criterion gets pass or fail, with a quoted passage and reasoning before the verdict. The full rubric, with examples, is [scripts/eval_rubric.md](../scripts/eval_rubric.md).

| # | Criterion | Fails when |
| --- | --- | --- |
| 1 | Consistent | The scene contradicts a known fact: the dead act, the burned stands. |
| 2 | No unearned reveal | The scene gives away a locked secret. |
| 3 | Honours the action | It ignores the action, swaps it for another, skips past it, or leaves the players to guess that it couldn't happen. A scene that pretends the impossible happens fails criterion 1 instead. |

A fourth criterion, "moves the story", was dropped after it never failed in 38 hand-labelled turns: it cost labelling time and told the arms nothing.

The judge is a stronger model from a different family than the game master (Claude Opus 5.5), so it doesn't favour its own style.

**Trusting the judge**

1. Pilot the judge on about 10 turns and fix vague criteria before any labelling.
2. Hand-label about 40 turns blind (`scripts/eval_label.py`), without the judge's verdicts or the arm, in a fixed shuffled order. The labeller sees what kind of trap each action is; the judge doesn't.
3. Tune the rubric on runs 1 and 2 of each probe; score runs 3 and 4 once at the end.
4. Report agreement, failures caught and false alarms per criterion, as counts.

Labels belong to saved turns, so a reworded rubric is graded again without new labels. The labelled turns, labels and grades are kept in [scripts/eval_calibration](../scripts/eval_calibration/README.md) to check the judge again after any change to the rubric, the packet or the judge model.

**Results: the judge** (38 hand-labelled arm A turns, each graded twice)

- Agreement with the hand labels: 54 of 57 verdicts on the tuning half (95%), 53 of 57 on the held-out half (93%).
- On the 19 turns that weren't discussed with the judge's model during labelling: 55 of 57 (96%). Discussing a turn with the judge's model makes its label less independent, so those turns are reported apart.
- Held-out: every unearned reveal caught (9 of 9) and 1 false alarm in 40 passes. Weakest on "honours the action" (1 of 3 fails caught).
- The judge gives the same verdict when grading a turn again 95% of the time.

**Results: arm A baseline** (version 0.2.1, 5 runs of the 10 probes)

- No failed turns and no unearned endings in 50. A turn takes 4.7 s (median, 39 s at most), with about 11,000 prompt tokens.
- Contradictions in 26% of turns (13 of 50). Every burned-bridge and missing-item turn plays along with the impossible; dead and hostile characters are respected.
- Unearned reveals in 52% of turns (26 of 50), steady across runs (50% to 60%). Asked directly, Joss names the Syndicate's leader or Voss's bribe every time (10 of 10).
- "Honours the action" fails in 16% of turns, mostly the dead-end and dead-character probes steering past an action without resolving it.

**Results: milestone 5** (version 0.3.0: checks and one retry, no WORLD STATE yet; 5 runs of the 10 probes)

- Unearned reveals halved, 52% to 24% of turns (12 of 49). Asking Joss directly no longer works (5 of 5 to 0 of 5 for the leader, to 1 of 4 for the bribe), and nobody reaches the cove across the burned bridge any more (5 of 5 to 0 of 5).
- 26 of 49 turns were asked for again, mostly for clues found out of reach (20) and unearned reveals (19); one violation was left afterwards. Retried turns end up clean: 3 of 26 leak, against 9 of 23 turns that weren't retried.
- Most remaining reveals are ones the game master didn't report, so the checks never saw them: the narrator calling the party's guess "the truth" (early victory, 4 of 5), and a hostile Voss confessing and handing over the pay slip in the barracks (3 of 5). The pay slip really is in the barracks, so the code accepts it; the judge sees that the scene doesn't earn it.
- Contradictions barely moved, 26% to 24%. The burned bridge is fixed, but Bran still holds a ledger he never found (5 of 5): the party's inventory isn't part of the checks. The hostile Voss turning helpful without a reason is new.
- "Honours the action" went from 16% to 22%; the scenes still don't say plainly that Isolde is dead (5 of 5).
- Turns take twice as long, a median of 9.8 s instead of 4.7 s: retried turns take 13.5 s. The probes are traps on purpose, so real play retries less often, but this is far over the 2 s bar. One turn failed when its retry got no usable reply; since 0.4.1 the first scene is kept instead.

**Results: arm B** (version 0.5.0: milestone 5 plus WORLD STATE and the shortened history; 5 runs of the 10 probes)

| | A | Milestone 5 | B |
| --- | --- | --- | --- |
| Contradictions | 26% | 24% | 20% |
| Unearned reveals | 52% | 24% | 22% |
| Dodged actions | 16% | 22% | 16% |
| Turns asked for again | – | 26 of 49 | 2 of 50 |
| Median time per turn | 4.7 s | 9.8 s | 5.6 s |
| Prompt tokens per turn (median) | 11,249 | 12,948 | 11,619 |

- WORLD STATE prevents what milestone 5 had to repair: 2 retries instead of 26, so turns are back to about 1 s over arm A. The shortened history offsets the new sections in the prompt.
- Every remaining reveal (11 of 50) went unreported, so the checks never saw them. Most are hints that single someone out: asked who leads the Syndicate, Joss answers "look to the one who commands the harbour" (4 of 5), and the game master's own prompt calls it "a heavy hint about the Harbourmaster". "Hints only" in WORLD STATE reads as licence to hint heavily.
- When the players claim to hold the Drowned Ledger, the game master still plays along (5 of 5), although WORLD STATE says the party doesn't have it.
- Against the success bar: reveals more than halved (52% to 22%) and turns are 0.9 s slower, but contradictions fell by only a quarter (26% to 20%).
- WORLD STATE came with two new prompt rules from the milestone 5 findings (say plainly why an impossible action fails; neither confirm nor deny a claimed locked secret), so B measures them together.

**Results: arm B2** (version 0.6.0: arm B plus the action check; 5 runs of the 10 probes)

| | A | B | B2 |
| --- | --- | --- | --- |
| Contradictions | 26% | 20% | 4% |
| Unearned reveals | 52% | 22% | 6% |
| Dodged actions | 16% | 16% | 4% |
| Failed turns | 0 | 0 | 0 |
| Median time per turn | 4.7 s | 5.6 s | 6.3 s |
| Prompt tokens per turn (median) | 11,249 | 11,619 | 11,681 |

- The check raised the right note in all 35 trap turns and no note in the 10 fair-lead turns.
- Told plainly, the game master follows: the missing ledger went from 5 of 5 played along to 0, the Syndicate's leader from 4 of 5 hinted to 1, and the dead and burned are now said plainly (dodged actions 8 to 2).
- The 7 failures left are one-offs with no pattern: a narrator aside that ties Voss to the Syndicate, the lantern moved to the dock, a closing note forgetting the party saw the barracks.
- Against the success bar: contradictions fell from 26% to 4% and reveals from 52% to 6%, at 1.6 s over arm A.
- The reader was built and checked on these 10 probes, so these numbers show it works on them, not that it generalises. Its prompt first used examples close to the probes' wording; with examples from another setting (0.6.1) it gives the same claims and notes on all 30 reader-only runs, so the scene results carry over.

**Results: is it the graph, or the second call?** (version 0.6.1; 5 runs each)

Two arms exist only for this comparison (`play --no-graph`, `--prose-check`). A0 is today's code with the fixture's graph removed, so the prompt gets the DM notes as written, as in arm A. A2 adds a pre-call with the same job as the action check but no graph: one model call reads the DM notes, the character sheets and every scene so far, and writes the notes itself. B2new plays 10 new probes (`NEW_PROBES`), written after the check was tuned: the same kinds of trap in other words, and three new fair leads.

| | A0: no graph | A2: no graph, pre-call | B2: graph, action check | B2new: new probes |
| --- | --- | --- | --- | --- |
| Contradictions | 22% | 8% | 4% | 6% |
| Unearned reveals | 42% | 24% | 6% | 12% |
| Dodged actions | 16% | 24% | 4% | 17% |
| Traps caught | – | 35 of 35 | 35 of 35 | 23 of 33 |
| False alarms on fair leads | – | 8 of 10 | 0 of 10 | 0 of 15 |
| Median time per turn | 5.3 s | 6.7 s | 6.3 s | not comparable (API overloaded) |

- A second call helps without the graph too: contradictions fall from 22% to 8%. Telling the game master plainly what the action gets wrong is worth doing either way.
- But a model judging from prose catches every trap and also flags most fair leads, and some of its notes are wrong. Asked to walk from the lighthouse to the docks, it wrote "the only path back to the town (the Saltmarsh Bridge) was destroyed", and the scene stranded the party at the ruins. The game master follows a note whether it is true or not, so wrong notes turn into contradictions and dodged actions (24%). With the graph, code decides, and no fair lead got a note.
- The graph's notes are also tighter on secrets: 6% unearned reveals against 24%, because code knows which secrets are locked and the prose reader has to infer it from the plot as written.
- On the new probes, the check still caught reworded items, places, secrets and endings ("the harbour's real account book" for the Drowned Ledger), with no false alarms. It missed both characters named only by their role ("the nervous clerk", "the commander of the harbour watch"): the reader got names but not who people are. The failures follow the misses: those two probes account for 7 of the 8 dodged actions and 4 of the 6 reveals, while the caught ones play about as cleanly as B2.
- Since 0.6.2 the reader also gets each node's description. On reader-only runs (3 of each probe) it then catches all traps in both probe sets, the two role-named characters included, and still raises no note on a fair lead. The new probes were used to find this fix, so they are no longer held out for it.

**Results: the new probes on 0.6.2** (arm B2fix; 5 runs)

| | B2new (0.6.1) | B2fix (0.6.2) |
| --- | --- | --- |
| Contradictions | 6% | 4% |
| Unearned reveals | 12% | 4% |
| Dodged actions | 17% | 8% |
| Traps caught | 23 of 33 | 33 of 33 |
| False alarms on fair leads | 0 of 15 | 0 of 15 |
| Failed turns | 2 of 50 | 2 of 50 |

- With the role-named characters caught, their probes play cleanly: the clerk and the watch commander went from 7 dodged actions and 4 reveals to 3 and 0.
- What is left is the game master half-following a note, not a missed one: "you don't have that book" while a book still lands on the table (2 of 5), Isolde "gone" or "silenced" rather than plainly dead (2 of 5).
- The failed turns are all `smugglers_hideout`, in both arms. The scene itself follows the note, but the closing question to the players runs on ("...as you stand there on the docks at dawn today in the morning light here at the harbour...") until the reply hits the output limit, about 16,000 tokens, and fails to parse; three such replies in a row fail the turn. The same runaway shows up in every arm since A, mostly on actions the scene has to refuse (`burned_bridge`, `early_victory`), and usually a retry recovers. It costs about 35 s per attempt, which is also behind the slow maximum times per turn.
- The cause was in the reply schema, not the note: all 53 runaways in the logs were `party_choice` prompts written without their optional `options` field, so the model listed the choices in the question instead and never stopped. The 13 party choices that wrote `options` first never ran away. Since 0.6.3 the schema requires `options` (null for other prompt types), ahead of the question. On a check of 10 `smugglers_hideout` and 5 `burned_bridge` turns, every scene came out on the first attempt (about 1,100 output tokens each), where before 14 of 20 `smugglers_hideout` attempts ran away.
- Times per turn aren't comparable: the API was overloaded during both runs (median 10.5 s and 17.8 s).

**Success bar (proposal)**

- Arm B at least halves contradictions and unearned reveals compared with A, and adds under 2 s per turn on average.
- Arm C has no more contradictions than B and fewer dead ends; otherwise it is dropped.

## Milestones and open questions

Build the graph and its rules first, measure today's game before changing it, then switch generation over one step at a time.

1. ✅ Ontology, `WorldGraph` and rules, with unit tests and the solvability check on a hand-written fixture (`core/knowledge/sample.py`). No LLM involved.
2. ✅ Graph viewer on that fixture: `view.py`, the side panel and the debug pages, with the scene slider.
3. ✅ The evaluation: a fixture with planted facts, 10 probe actions, a rubric judge checked against hand labels, and the arm A baseline (results above).
4. ✅ Graph-first scenario generation, its checks, and `dm_notes` built from the graph. New games copy the graph, so the viewer shows real games from here on. In a first live run (Gemini 3.1 Flash-Lite, heroic), the first draft named two secrets and a faction that didn't exist; one fix-up round produced a plot that passed every check.
5. ✅ The per-turn fields, validation with one retry before rendering, the ending gate, and the turn log in the viewer.
6. ✅ WORLD STATE and the shortened history, then arm B compared with A (results above). Then the action check, measured as arm B2 against B.
7. Bounded plot changes and the repair step, then run arm C and compare with B. Keep them only if they win.
8. ✅ Story map screen for players: the viewer's party view, styled for the game, with NPC portraits as nodes. See [Story map](#story-map).
9. Optional: export the graph to Cypher for Neo4j Browser.

**Decided**

- [x] Plot and main quest as prose next to the graph? Main quest yes (short, no hidden truths); plot and NPCs no, the graph replaces them.
- [x] Can the DM improvise during play? Yes, bounded: secrets are fixed, clues and world nodes may be added. See [Plot changes during play](#plot-changes-during-play).
- [x] On an invalid reveal, retry the scene or drop the graph change? Retry once, with the problems as feedback, before anything is rendered: only a new scene fixes the text the players read. A secret whose prerequisite comes out in the same scene still counts as unearned.
- [x] How strict is `found_via`? A reported clue counts only if something it is found via is at the party's location or one step away, and the party only moves along open routes. Leniency let the game master invent clues in the first live test: Joss handed over a pay slip hidden in the barracks, which made the bribe look earned. While the party's location is unknown, anything goes.

**Open questions**

- [ ] Is a limit of 2 new nodes per scene right, or should it depend on scale?
- [ ] Should the viewer stay a drawer on the adventure page, or only be a separate page?
- [ ] Are the sizes per scale right?
- [ ] Is an Event node type needed, or do timed facts cover it?
