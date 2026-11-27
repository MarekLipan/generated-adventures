# Architecture

Generated Adventures is a NiceGUI web app on top of a game engine. The engine asks
an LLM to run the story as a dungeon master, applies what happened to the party,
and has image and voice models illustrate and narrate each scene.

## Components

```mermaid
flowchart TD
    Browser["Browser"] --> UI

    subgraph web["webapp: NiceGUI UI"]
        UI["components/<br/>scenario picker, hero creation,<br/>adventure, table talk, recap, story map;<br/>mcp_seat: agents in heroes' seats"]
        GMServer["mcp_gm<br/>an agent as game master"]
        Flow["services/game_flow<br/>the UI's entry point into the engine"]
        UI --> Flow
    end

    subgraph engine["core: game engine"]
        Game["game<br/>game state and turns"]
        Gen["generation/<br/>scenarios, characters, scenes, actions,<br/>players, gm, recap"]
        Helpers["prompts, character_updates, names"]
        LLM["llm<br/>pydantic-ai agents, retries"]
        Chair["chair<br/>the game master's chair"]
        Media["media<br/>images and narration"]
        Store["persistence<br/>saves as JSON"]
        Img["image_backends, flux3_backend<br/>FLUX 3 Klein, Gemini, HTTP"]
        TTS["tts_backends<br/>Kokoro, Gemini"]
        Game --> Gen
        Game --> Store
        Gen --> Helpers
        Gen --> LLM
        LLM -->|"game master's jobs<br/>when an agent runs the game"| Chair
        Chair -->|"summons, per job"| ClaudeCode["claude_code<br/>a run of Claude Code"]
        Gen --> Media
        Media --> Img
        Media --> TTS
    end

    Flow --> Game
    Flow --> Gen
    GMServer --> Flow
    Agent["an MCP client,<br/>such as Claude"] --> GMServer
    ClaudeCode -->|"takes its job"| GMServer
    LLM --> TextAPI[("Gemini API or an<br/>OpenAI-compatible server")]
    Img -.->|IMAGE_PROVIDER=http| Server["image_server<br/>local image server"]
    Store --> Saves[("data/games")]
    Media --> Files[("data/media")]
```

## One turn

```mermaid
sequenceDiagram
    actor Player
    participant UI as UI (adventure)
    participant Game as core.game
    participant Scenes as generation.scenes
    participant LLM
    participant Media as core.media

    Player->>UI: describes an action
    UI->>Game: advance_scene, via game_flow
    Game->>Scenes: generate_next_scene with the story so far
    Scenes->>LLM: rules, story so far, character sheets
    LLM-->>Scenes: GeneratedScene (text, stat and item changes, location, who is in frame, spoken lines)
    Scenes->>Scenes: apply character changes, resolve location and assets
    par
        Scenes->>Media: render the scene with reference portraits
    and
        Scenes->>Media: narrate, one voice per speaker
    end
    Scenes-->>Game: scene, updated party, assets, locations
    Game->>Game: save the game to data/games
    Game-->>UI: the new scene
    UI-->>Player: text, illustration, narration
```

The LLM answers in a structured format (a pydantic model), not free text, so stat
changes, inventory changes and art direction arrive as data the engine can apply.

## Data model

What a saved game is made of. Everything here is a pydantic model in
`core/models.py`, and a game is saved as one JSON document.

```mermaid
classDiagram
    direction LR
    class Game {
        id
        players
        art_style
        player_actions
    }
    class ScenarioTemplate {
        name
        genre
        scale
        one_liner
        dm_notes
        times_played
    }
    class Character {
        name
        strength, intelligence, agility
        current_health, maximum_health
        backstory, appearance, personality
        skills
        image_path
        assigned_voice
    }
    class InventoryItem {
        name
        purpose
    }
    class Scene {
        id
        text
        image_path
        voiceover_path
        game_status
        health, inventory, skill, stat changes
    }
    class PromptType {
        type
        prompt_text
        options
        target_character
        dice_type
    }
    class Asset {
        id
        name
        type
        description
        image_path
        assigned_voice
    }
    class Location {
        id
        name
        location_type
        description
        key_features
        atmosphere
    }
    class LocationReference {
        location_id
        time_of_day
        weather
        camera_angle
        focus_area
    }

    Game --> ScenarioTemplate : scenario_id
    Game *-- "1..*" Character : party
    Game *-- "*" Scene : story so far
    Game *-- "*" Asset : NPCs and objects
    Game *-- "*" Location : places
    Character *-- "*" InventoryItem : inventory
    Scene *-- "0..1" PromptType : what the players are asked
    Scene *-- "0..1" LocationReference : where it happens
    LocationReference ..> Location : location_id
    Scene ..> Asset : visible_asset_ids
```

The scenario is stored separately so it can be replayed: `dm_notes` holds the
hidden plot, which the LLM sees but players don't. Party members are also kept
as assets, so scene renders can use their portraits as references the same way
they use NPCs'.

## Model backends

Image and voice models sit behind two small interfaces, so the rest of the
engine doesn't care which one runs. `IMAGE_PROVIDER` and `TTS_PROVIDER` pick the
implementation, and `core/media.py` keeps one shared instance of each.

```mermaid
classDiagram
    direction TB
    class ImageGenerator {
        <<abstract>>
        generate_character_image(prompt, output_path, reference_images)
        generate_scene_image(prompt, output_path, reference_images, subjects)
    }
    class Flux3KleinImageGenerator {
        FLUX 3 Image Klein on this machine
        places each subject in its own box
        NF4 with CPU offload on NVIDIA
    }
    class GeminiImageGenerator {
        Gemini API
    }
    class HttpImageGenerator {
        sends requests to the local image server
    }
    class ImageServer {
        image_server.py
        keeps one backend loaded
    }
    class TTSGenerator {
        <<abstract>>
        synthesize(text, output_path)
        synthesize_segments(segments, output_path)
    }
    class KokoroTTSGenerator {
        Kokoro on the CPU
    }
    class GeminiTTSGenerator {
        Gemini API
    }

    ImageGenerator <|-- Flux3KleinImageGenerator
    ImageGenerator <|-- GeminiImageGenerator
    ImageGenerator <|-- HttpImageGenerator
    HttpImageGenerator ..> ImageServer : HTTP
    ImageServer --> Flux3KleinImageGenerator : hosts
    TTSGenerator <|-- KokoroTTSGenerator
    TTSGenerator <|-- GeminiTTSGenerator
```

## Module guide

All code lives in `src/generated_adventures/`.

| Module | Responsibility |
|---|---|
| `webapp/components/` | One module per screen or widget. Reads models; calls `game_flow` for everything else. |
| `webapp/services/game_flow.py` | What the UI and the MCP servers call: create and load games, generate scenarios and heroes, recaps, and the turn. While the heroes are chosen, it holds the archetypes and the seats left to their players (the game's AI player, or an agent at its seat), who choose from what is left once the person setting up is done; a table without people leaves every seat to its player. That is held in memory, and each hero is saved once written: a game loaded with its party unfinished starts the choosing again, the saved heroes keeping their seats (each fills the first free seat of whoever plays it). A turn collects every hero's move from wherever the hero is played (a person in the browser, an agent's seat, the game's AI player) and is played once the last one is in, as a task of the game's that every page and agent follows. Also table talk and agents' seats. It also summons Claude for the heroes it plays: when such a hero has its hero to choose, a move the scene waits for, or words to answer, one run at a time per hero sits in its seat by a secret header and does it; the hero's Claude conversation is saved on the hero (`Character.conversation`) and resumed on every run. A game plays while a page has it open (`components/keep_open.py` tells it which pages show which game): a minute after the last one leaves, it closes, stopping Claude's hero runs and summoning nobody, and outside agents are told the table is closed; a page opening it again opens it. |
| `webapp/main.py`, `webapp/cli.py` | App wiring (routes, static files, model warm-up, Claude summoned as the game master at the app's own address) and the `adventures` command. |
| `core/game.py` | Game state in memory: turns, the party, saving after each change. |
| `core/generation/` | The LLM-driven steps: `scenarios`, `characters`, `scenes`, `actions` (reading what a player's action takes for granted), `players` (the AI companions' agent, which chooses its hero and plays it, with its tools for asking the game master and talking to the party), `gm` (the game master's answers to questions between scenes), `recap`. |
| `core/prompts.py` | Prompt text: genre and stakes steering, scene rules, portrait cues. |
| `core/shots.py` | Shot types for scene illustrations (looming threat, over the shoulder, clash, ...). The scene writer picks one per scene; its slots give each figure a box and a staging note. |
| `core/character_updates.py` | Applies a scene's health, stat, skill and inventory changes to the party. |
| `core/knowledge/` | The story knowledge graph: ontology, timed facts, plot rules and checks, graph-first scenario plots, WORLD STATE and the action check, and what the debug graph viewer and the story map draw. See [knowledge-graph.md](knowledge-graph.md). |
| `core/names.py` | Tolerant name matching, since LLMs don't always spell names the same way. |
| `core/llm.py` | The text model (Gemini or an OpenAI-compatible server) and the retry policy: replies are capped in length and time, a busy API is retried with backoff (then `ModelUnavailableError`, naming the model and HTTP status), and an unusable reply is asked again from scratch (then `GenerationError`). The UI's error panel says which of the two happened. Every call goes through `LoggedModel`, and names its role: the game master's, or a player's (an AI companion's), which never reaches the chair. |
| `core/chair.py` | The game master's chair. In a game whose game master is an agent (`Game.game_master`), every game master's job (the adventure, reading actions, scenes, answers at the table, recaps) waits here for an agent instead of going to the model: the same prompt, the same reply schema, the same checks after. A job's tools (the dice) run here when the agent calls them. A job its agent leaves untouched for five minutes goes back in the queue. In a game whose game master is Claude, each job also summons Claude for it (`core/claude_code.py`), which takes that job and stops; a follow-up job resumes the conversation of the run it follows up on, a run that stops without answering is summoned again (three times in all, then the job fails), and a job the game stops waiting for stops its run. A closed game (nobody has it open) summons nobody; opening it again summons Claude for its waiting jobs. |
| `core/claude_code.py` | One run of Claude Code (`claude -p`) at one role's MCP server, for one piece of work: no built-in tools, no MCP server but the role's, in its own folder outside the project (`~/.generated-adventures/agents`). A run may carry headers to its server (a hero's seat knows its run by a secret one), and a conversation Claude Code has deleted raises `ConversationGone`. Each run is written to the game's log. |
| `core/game_log.py` | The game log: every text-model prompt and reply, image request and final image prompt, and player action, per game in `data/logs/games/<game_id>.log`. The process log goes to `data/logs/app.log`. |
| `core/media.py` | Shared image and voice model instances, media folders, scene and portrait rendering. |
| `core/image_backends.py` | The image backend interface and `SceneSubject` (who is in frame, doing what, where, with which reference), Gemini, and the HTTP client for `image_server`. |
| `core/flux3_backend.py` | FLUX 3 Image Klein, the default local backend. Writes the structured caption the model was trained on: each subject cited by id with its own box and reference image. |
| `core/tts_backends.py`, `core/voice_casting.py` | Kokoro and Gemini narration; a consistent voice per character. |
| `core/persistence.py`, `core/models.py`, `core/config.py` | JSON saves, the pydantic data models, and settings from `.env`. |
| `image_server.py` | Optional local image server that keeps the image model loaded, on this machine or another one on your network. |
| `webapp/mcp_seat.py` | Heroes' seats: MCP over HTTP at `/seat/mcp`, inside the web app so it shares live games with the browser. An agent chooses the hero of an agent's seat left to it (`choose_hero`), or sits in the seat of a hero an agent plays (one agent per seat, by MCP session), and plays it with what a player sees (scene, table talk, story map, sheets); it has no tool for the plot. Its moves go into the game's turn. A run of Claude the game summoned for one of its heroes plays here too, known by its seat's secret header instead of its MCP session. |
| `webapp/mcp_gm.py` | The game master's chair over MCP: HTTP at `/gm/mcp`, inside the web app because the jobs wait in the engine's memory. Four tools: `next_job`, `use_tool`, `answer`, `leave_chair`; Claude, summoned for a job, takes that one with `next_job(job=...)`. It shows the plot, so it is a different server from the seat. |
| `mcp_desk.py` | The GM's desk: a read-only MCP server (stdio, registered in `.mcp.json`) that lets an AI assistant debug games and eval runs: a scene's full record, the story graph at any scene, the model calls of a turn, eval results. Text only, never pictures. |
| `mcp_refusals.py` | Lets an agent read why an MCP tool refused (an unknown game, a turn already played): mcp hides the message of any other exception. |
| `mcp_pages.py` | A long tool result in parts (`next_job` and `look` take `part`): Claude Code saves a result over about 50 KB to a file, which a summoned run of Claude, without file tools, can't read. |

## Rules

These are checked in CI by [import-linter](https://github.com/seddonym/import-linter)
(`uv run lint-imports`; see `[tool.importlinter]` in `pyproject.toml`), so the
diagram above can't silently drift from the code:

1. The game engine (`core`) does not import the web UI.
2. UI components reach the engine only through `services/game_flow`. Reading
   models and config directly is allowed.
3. Generation steps do not import game state or persistence. `game` calls them, so
   the reverse would be a cycle.
4. The story knowledge graph (`core/knowledge`) imports no other game module.
   `models.py` stores its types in the save, so the reverse would be a cycle.

## Where data lives

Everything a player creates lives under `DATA_DIR` (default `data/`, relative to
the working directory):

- `data/games/<game>.json`: one save per game.
- `data/scenarios/templates/`: generated scenarios, reusable across games.
- `data/media/{characters,scenes,voiceovers,assets,photos}/<game>/`: portraits,
  scene images, narration and uploaded player photos.

Saves refer to media by URL (`/static/scenes/<game>/<file>`), and the web app serves
`data/media` at `/static`. The app's own CSS is served at `/ui`.

Image and voice models are loaded once per process and shared. The web app starts
loading them in the background at startup, so the first scene doesn't wait for a
30-60 s model load.
