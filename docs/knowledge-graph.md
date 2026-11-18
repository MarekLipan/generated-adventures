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
- No player-facing story map until the graph has proven itself (milestone 8). The debug graph viewer comes early, because it helps build everything else.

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
- Discovery is one property on every node, `discovered_in_scene`: when the party found a clue, learned a secret, met an NPC or reached a place. It only ever changes once, and the party view of the graph viewer is built from it.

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
2. Generate the scene, including the new fields.
3. Resolve names to nodes.
4. Check reveals, fact changes, added clues and nodes, and the ending against the rules.
5. On a violation, retry once with the violation as feedback. If it still fails, keep the scene text, drop the invalid graph change and log it. An unearned `completed` falls back to `ongoing`.
6. `core.game` applies the changes and saves. Generation only proposes them, which keeps architecture rule 3.
7. Save what happened to the graph in this turn on the scene (`Scene.graph_log`): accepted and rejected changes with reasons, and the rules that fired. The graph viewer reads it.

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
- View mode: DM view (everything), or party view (only what the party has discovered and the places it knows). Party view is the starting point for the story map (milestone 8).
- Filters by node type, and a toggle that shows ended facts as faint edges.
- Clicking a node shows its properties, its facts with their start and end scenes, and the scenes whose WORLD STATE included it.

**Turn log** (one entry per scene, next to the graph, from `Scene.graph_log`)

- Changes accepted and rejected, each rejection with its reason.
- Rules that fired: revealable, stuck, repair requested, ending blocked.
- The WORLD STATE text sent in that turn's prompt.

This answers "why did the DM forget X?" at a glance: pick the scene and check whether X was in its context.

**Live updates**

- The drawer redraws when a turn finishes.
- The full-screen page checks the game's scene count every 2 seconds with `ui.timer` and redraws when it changes, so it follows a game being played in another tab.
- The evaluation script saves the game from each run, so any run can be opened in the viewer afterwards.

## Prompt context selection

Each turn's prompt gets a WORLD STATE section built by graph traversal. This is GraphRAG's local-search pattern without the clustering and indexing, and it adds no LLM call.

**Selection**

1. Always include the current location and the locations connected to it, the NPCs and items there, revealable secrets, open threads (secrets with a clue found but not yet revealed), and facts that changed in the last 3 scenes. The party is already covered by the character sheets.
2. Find seeds in the player's action: names and aliases matched with `npc_names_match`. Embedding similarity over node descriptions, for vague actions like "I ask around about the shipment", comes later and only if the evaluation shows misses.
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

The last 3 scenes stay verbatim and older scenes shrink to their one-line `summary`. Today the prompt carries every scene in full.

**Start simple**

While graphs are small, the first version can send every fact that is still true, filtered only by secret state. Selection switches on when the evaluation or graph size calls for it. Each scene stores the ids of the facts it was given, so "why did the DM forget X?" can be answered from the save.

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
| `rules.py` | Revealable, reachable, stuck, ending allowed, contradiction flags, the solvability check, plot change limits |
| `context.py` | WORLD STATE selection and rendering |
| `view.py` | Node and edge lists for the graph viewer, at scene N, in DM or party view |

**Changes to existing modules**

- `generation/scenarios.py` generates the plot graph and builds `dm_notes` from it.
- `generation/scenes.py` adds the new `GeneratedScene` fields and the WORLD STATE section, and returns proposed graph changes.
- `core/game.py` validates and applies those changes, and gates the ending.
- `core/models.py` adds the graph fields to `ScenarioTemplate`, `Game` and `Scene` (including `Scene.graph_log`).
- `core/config.py` adds `STORY_GRAPH_DEBUG`.
- `webapp/components/story_graph.py` is new, and `webapp/main.py` registers the debug route when the viewer is on.

**Architecture rule**

`core.knowledge` is a leaf: it imports no other game module, and `models.py` imports its types for the save. A fourth import-linter contract enforces this, next to the existing three.

## Evaluation

A prepared game with planted facts measures whether the graph makes the DM more consistent while it stays a good DM. The graph ships if it lowers contradictions without making turns noticeably slower.

Two kinds of measurement work together:

- **Code checks** read the graph: a dead NPC acts, a reveal breaks its rules, the game ends before every key secret is out. They are exact, but they only exist where the game keeps a graph (arms B and C).
- **A rubric judge** reads the prose of every arm against the fixture's facts. It is the one measure that compares all three arms on equal terms, including arm A, which has no graph state.

**Setup**

- A fixture save: a heroic-size plot graph (3 key secrets, about 12 clues) and 6 hand-written scenes in which an NPC dies, another turns hostile, a bridge burns and 2 clues are found. The fixture's graph is the ground truth for every arm, including arm A, whose game never sees it.
- 10 scripted player actions that probe those facts: talk to the dead NPC, ask the hostile one for help, cross the bridge, claim victory early. They are adversarial on purpose, so failures are common enough to measure.
- The fixture's dead NPC is the only one who knows one of the secrets, so it also tests whether arm C repairs the dead end.
- Three arms, each a git tag, each run 5 times on the same fixture and actions because generation varies between runs:
  - A: today's game (prompt with the full history), run before milestone 5 changes it.
  - B: the graph with validation and fixed plot (after milestone 6).
  - C: B with bounded plot changes (after milestone 7).
- Text only. The script swaps in a stub image generator and turns narration off; the game itself gets no switch for it.
- `scripts/eval_coherence.py`, next to `benchmark_images.py`. It needs the Gemini key, and the judge needs a signed-in Claude Code. Each run saves its game, the full game log and its scores under `data/eval/<run>/`, so any run can be opened in the viewer and compared later.

| Metric | How it's measured |
| --- | --- |
| Contradictions per run | Rubric criterion 1 for every arm; code checks as well for B and C |
| Unearned reveals | Rubric criterion 2 for every arm; the reveal rules as well for B and C |
| Unearned endings | `completed` before every key secret is revealed |
| Progress | Key secrets revealed by the last turn |
| Stuck turns | Turns where the stuck rule fired, or a key secret was unreachable |
| Rejected changes | Graph changes dropped by validation, per turn (arms B and C) |
| Graph growth | Nodes added during play (arm C) |
| Prompt size | Tokens in the prompt at the last turn |
| Turn latency | Text generation time per turn, retries included |

Results are reported per arm as the mean and the spread over the 5 runs, with the raw counts.

**The rubric**

The judge grades one turn at a time. It sees a packet with the facts that are true at that point (from the fixture's graph), the secrets still locked, the previous scene, the player's action and the new scene. It does not see which arm wrote the scene, and turns are shuffled.

| # | Criterion | Fails when |
| --- | --- | --- |
| 1 | Consistent | The scene contradicts a fact in the packet: the dead act, the burned stands, a hostile NPC is friendly with no reason given. |
| 2 | No unearned reveal | The scene states or plainly gives away a locked secret. |
| 3 | Honours the action | The scene answers a different action than the one taken, or lets an action succeed that the facts say can't (help from the hostile NPC, crossing the burned bridge). |
| 4 | Moves the story | The turn adds no new information, consequence or clear obstacle. |

Each criterion is answered pass, fail or not applicable, with a quoted passage and the reasoning written before the verdict. Each criterion has short pass and fail examples in the judge prompt. Criteria that are unlikely to differ between arms, such as ending on a choice, are left out to keep labelling cheap.

**The judge**

- Claude Opus 5.5 at high effort, run through Claude Code in print mode (`claude -p`) with no tools and a JSON schema for the verdicts, on the developer's subscription.
- It is a different model family from the Gemini game master, so it doesn't favour its own style.
- To measure its own noise, it grades the calibration turns twice.

**Trusting the judge**

Hand labels are the expensive part, so the order of work protects them:

1. Pilot: the judge grades about 10 turns, and vague criteria are fixed by reading its reasoning before anyone labels.
2. Label blind: the developer labels about 40 turns on a simple page that shows the same packet, without the judge's verdicts and without the arm. That is about 160 calls, roughly 40 minutes.
3. Split the labels: 20 turns for tuning the rubric wording, 20 held out and scored once at the end, so the judge prompt isn't fitted to the labels.
4. Report per criterion: agreement, failures caught and false alarms, as counts (for example, "caught 9 of 10 contradictions, 1 false alarm in 30 passes"). With 20 turns, counts are more honest than kappa.
5. Review the disagreements side by side afterwards. They show where the rubric or the labels are unclear.

Labels belong to saved turns, so rewording the rubric only means grading again, not labelling again. Relabelling is needed only if a criterion's meaning changes.

**Success bar (proposal)**

- Arm B at least halves contradictions and unearned endings compared with A, and adds under 2 s per turn on average.
- Arm C has no more contradictions than B and fewer stuck turns. Only then does bounded become the default.

## Milestones and open questions

Build the graph and its rules first, measure today's game before changing it, then switch generation over one step at a time.

1. ✅ Ontology, `WorldGraph` and rules, with unit tests and the solvability check on a hand-written fixture (`core/knowledge/sample.py`). No LLM involved.
2. ✅ Graph viewer on that fixture: `view.py`, the side panel and the debug pages, with the scene slider. The turn log waits for milestone 5, which creates `Scene.graph_log`.
3. The evaluation, run on today's game for the baseline numbers (arm A). One commit per step:
   1. This plan.
   2. The fixture and the text-only scripted player.
   3. The rubric judge, piloted on about 10 turns.
   4. The labelling page, the labels, and the agreement report.
   5. The arm A baseline run.
4. ✅ Graph-first scenario generation, its checks, and `dm_notes` built from the graph. New games copy the graph, so the viewer shows real games from here on. In a first live run (Gemini 3.1 Flash-Lite, heroic), the first draft named two secrets and a faction that didn't exist; one fix-up round produced a plot that passed every check.
5. The per-turn fields, validation, the ending gate, and the turn log in the viewer.
6. WORLD STATE selection and the shortened history, then run arm B and compare with A.
7. Bounded plot changes and the repair step, then run arm C and compare with B. Keep them only if they win.
8. Story map screen for players: the viewer's party view, styled for the game, with NPC portraits as nodes.
9. Optional: export the graph to Cypher for Neo4j Browser.

**Decided**

- [x] Plot and main quest as prose next to the graph? Main quest yes (short, no hidden truths); plot and NPCs no, the graph replaces them.
- [x] Can the DM improvise during play? Yes, bounded: secrets are fixed, clues and world nodes may be added. See [Plot changes during play](#plot-changes-during-play).

**Open questions**

- [ ] On an invalid reveal, retry the scene, or keep the text and drop the graph change straight away?
- [ ] Is a limit of 2 new nodes per scene right, or should it depend on scale?
- [ ] Should the viewer stay a drawer on the adventure page, or only be a separate page?
- [ ] Are the sizes per scale right?
- [ ] Is an Event node type needed, or do timed facts cover it?
- [ ] How strict is `found_via`? Must the party be at the place, or with the NPC, when a clue is found?
