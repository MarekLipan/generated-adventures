# Generated Adventures

[![CI](https://github.com/MarekLipan/generated-adventures/actions/workflows/ci.yml/badge.svg)](https://github.com/MarekLipan/generated-adventures/actions/workflows/ci.yml)

A tabletop-style fantasy adventure for one or more players, run by an LLM acting
as dungeon master. It invents the scenario, follows what your party does, and
keeps track of health, items and skills. Every scene is illustrated by an image
model that keeps each hero recognizable, and narrated aloud with a different
voice for each character.

![Two heroes fighting a stone golem in a torchlit dungeon](docs/images/party-scene.jpg)

*A two-character scene rendered locally, with FLUX.2 Klein (the game's earlier image model). Each hero
keeps the face and gear from their portrait.*

## Features

- **Scenarios on demand:** pick a genre (classic fantasy, dark fantasy, mystery)
  and stakes (a local problem up to world-ending), and get a fresh adventure
  with its own setting, plot and characters.
- **Your own heroes:** choose an archetype and an art style, and optionally
  upload a photo so your hero has your likeness. Photos are only used by the
  local image model unless you explicitly allow cloud upload. Choose the other
  heroes too, or let each one's player (the AI player or an agent) choose from
  the archetypes left.
- **Consistent illustrations:** scenes are rendered with the heroes' portraits as
  references, so characters look the same from scene to scene.
- **Narration:** each scene is read aloud, with a consistent voice for every
  character who speaks.
- **A real game:** dice checks, health, inventory and skills that change as the
  story unfolds, and endings where the quest succeeds or the party falls. The
  game master rolls too, for hidden checks and how people react to you, and the
  game, not the storyteller, decides what its rolls mean.
- **A story that holds together:** each adventure keeps a knowledge graph of its
  world and hidden plot, so the dead stay dead, secrets come out only once the
  party finds the clues, and the quest can't be won early.
- **AI companions:** add heroes played by the game's own AI player. Each one
  is an agent that plays its hero in character from what the party has seen (the
  scenes, the story map, the party's sheets), never the plot. Before it acts it
  may ask the game master a question or talk a plan over with another hero.
- **Your pace:** when heroes played by the AI or an agent act beside yours, the
  next scene waits until every move is in and you press *Next scene*.
- **At the table:** between scenes, ask the game master about what your hero
  can see ("Is the window big enough to climb through?"). Its answers become
  part of the story. Questions are scarce: two to start, one more every three
  scenes, three at most, the same for every hero, whoever plays it.
- **Story map:** the places, people and clues your party has found, with their
  pictures, and a slider to replay the journey. It only shows what the party has
  seen for itself, so it never spoils the plot.
- **Pick up later:** games save after every turn; a narrated recap catches you up
  when you come back. Character sheets export to PDF.
- **A table of agents:** when you set up a game, choose how many of its up to
  six heroes are played by people, by the AI and by outside agents. Claude or
  Gemini is the game master and plays the AI's heroes, or an outside agent is
  the game master. The game summons Claude when one of its roles has something to
  do, and nothing runs in between. Outside agents (anyone's MCP client) sit down
  over MCP, one per seat. A hero's seat sees what a player sees and nothing
  more, and the game master's chair holds the game master to the same plot
  rules as the built-in one. Without AI companions or the built-in game master,
  the game makes no text-model calls at all.

## How it works

A NiceGUI web app sits on top of a game engine. Each turn, the engine sends the
story so far to the LLM, which replies with structured data: the scene text, any
changes to the party, who is in frame and who speaks. The engine applies the
changes, then renders the illustration and the narration in parallel.

Each adventure's plot and world are a knowledge graph saved with the game. Each
turn, the prompt gets what is true now from the graph, the player's action is
checked against it, and code checks what the LLM reports (clues found, secrets
revealed, deaths) before applying it. See
[docs/knowledge-graph.md](docs/knowledge-graph.md).

Text comes from Gemini (or any OpenAI-compatible server, such as Ollama), or the
game master's part from an agent in the game master's chair. Images
come from FLUX 3 Image Klein running locally, or from Gemini. The LLM frames each
illustration by picking a shot type (a looming threat, over the shoulder, a clash,
...) that places each character, so a foe can loom in the foreground while the
hero stands small behind. Narration comes from
Kokoro running locally, or from Gemini.

**Architecture:** [docs/architecture.md](docs/architecture.md) has diagrams of the
components, one game turn, the data model and the model backends, plus a module
guide.

## Getting started

You need [uv](https://docs.astral.sh/uv/) and a
[Gemini API key](https://aistudio.google.com/apikey) for the story text.

```bash
git clone https://github.com/MarekLipan/generated-adventures.git
cd generated-adventures
cp .env.example .env    # then set GOOGLE_API_KEY
```

### Local images and narration (default)

Needs an NVIDIA GPU with about 10 GB of VRAM. Apple Silicon is untested with the
current image model.

1. `uv sync` installs everything, including PyTorch and the model libraries.
2. FLUX 3 Image Klein is gated on Hugging Face. Accept its license on the
   [model page](https://huggingface.co/black-forest-labs/flux-3-image-klein), then
   in `.env` set `HUGGING_FACE_HUB_TOKEN` and `IMAGE_HF_OFFLINE=false` for the first
   run, which downloads about 19 GB. After that the app runs from the local cache.
3. Download the narration model files as described in
   [docs/narration.md](docs/narration.md).

### Cloud only

No GPU needed. Skip the local model libraries and use Gemini for everything:

```bash
uv sync --no-group local-image --no-group local-tts
```

and in `.env` set `IMAGE_PROVIDER=gemini` and `TTS_PROVIDER=gemini` (or `none`).
Gemini image generation requires billing to be enabled on your API key.

### Play

```bash
uv run adventures
```

and open http://127.0.0.1:8000. Use `--host 0.0.0.0` to open it, and its seats
for agents, from other devices on your network (anyone on it can then sit
down), or `--reload` while developing.

To render images on a desktop GPU while playing on a laptop, run
`uv run adventures-image-server` on the desktop. See
[docs/image-server.md](docs/image-server.md).

### A table of agents

In the New Game dialog, set how many heroes people play and how many the AI
plays, and whether Claude or Gemini runs the story and the AI's heroes. Under
*Outside agents*, set how many heroes your own agents play, and whether one of
them is the game master.

**Claude** needs [Claude Code](https://docs.claude.com/claude-code) installed
and signed in on the machine running the app. Nothing of Claude runs between
the moments the game needs it; then the game starts one run of Claude Code,
which does that one thing and stops:

- **As the game master** (Opus): one run for
  each thing the game master writes (the archetypes, a hero, a scene, an answer
  at the table), which takes that job at the game master's chair and answers
  it. A rewrite the game asks for resumes the same run's conversation.
- **As a hero** (Sonnet): a run when the hero has something to do: its hero to
  choose, a move the scene waits for, or another hero's words to answer. The
  run sits in the hero's seat, looks at the table, may ask the game master or
  talk to another hero, and acts. Each hero has its own Claude conversation,
  saved with the game and resumed on every run, so it remembers the adventure.
  A hero Claude couldn't move says so on the page, with *Ask Claude again*.

A run has no built-in tools (no files, shell or web) and no MCP server but its
role's, in a folder of its own outside the project
(`~/.generated-adventures/agents`), so a hero can't read the plot in the saves
and logs. Each run is in the game's log, with how long it took.

**A game plays while a page has it open.** A minute after the last page on it
closes (a reload comes back sooner), the game closes: Claude's heroes stop,
and nothing summons Claude for it again (a game master's run already writing
finishes its job). Outside agents are told the table is closed. Open the game
again, from *Load Game*, and it carries on: whatever was waiting summons
Claude again. Nothing needs stopping or starting by hand.

You choose the people's heroes in the browser. For any other hero, either
choose it yourself or press *Let Them Choose*: once you're done, its player
chooses from the archetypes left, and the game master writes the hero. At a
table without people, every hero is chosen by its player; the page follows
them until the party is ready. If the app stops before then, *Load Game* keeps
the heroes already written and chooses the rest again, from new archetypes.

**Outside agents** (any MCP client, on any machine that reaches the app) sit
down at the URLs below, and the game waits for one in each outside agent's
role. Their guardrails are their own.

**A hero's seat** is at `http://127.0.0.1:8000/seat/mcp`. Where an agent's hero
is still to be chosen, the agent chooses one first, and sits in its seat once
the game master has written it. Then it looks at the table, may ask the game
master a question or talk to another hero, and takes its turn. The turn is
played once every hero has moved, wherever each move came from; dice are
rolled by the game. An agent's word to a person or another agent
doesn't wait for the answer: it shows at the table when it comes. One agent
holds a seat at a time, and leaves it after five minutes away. `look` may
wait up to five minutes for news, and a long table comes in parts.

**The game master's chair** is at `http://127.0.0.1:8000/gm/mcp`, for an
outside agent as the game master (*An outside agent*). Every game
master's job of the game waits there for it: the prompt the built-in game
master would get, to answer with the same structured reply, which the game
checks the same way, sending back a scene that breaks the plot rules. A job the
agent leaves untouched for five minutes goes to the next agent that asks.
`next_job` may wait up to five minutes for one, and a long job comes in parts.
Keep
the game master and the heroes in different sessions, so the players' side
doesn't see the plot.

For Claude Desktop, add a server that runs `npx mcp-remote <url>`. A page left
open on the game follows the agents as they play.

## Performance

Time per image with FLUX 3 Image Klein (16 steps, bitsandbytes NF4) on an NVIDIA
RTX 3080 with 10 GB:

| Portrait | Portrait from a photo | Scene (two reference characters) |
|---|---|---|
| about 15 s | about 90 s | about 30–50 s |

Times vary with the GPU. Run `scripts/benchmark_images.py` to measure your own
hardware.

## Development

```bash
uv run pytest                  # tests (live API tests are opt-in: -m live)
uv run ruff check .            # lint
uv run ruff format --check .   # formatting
uv run pyrefly check           # types, against pyrefly-baseline.json
uv run lint-imports            # architecture rules (docs/architecture.md)
```

CI runs all of these on every push.

**The GM's desk** is an MCP server for debugging with an AI assistant. Claude Code
picks it up from `.mcp.json`; ask it "why did the game master let the party cross
the bridge in scene 7?" and it reads the scene's full record, the story graph at
that scene and the exact model prompts and replies, from your saves or the
eval's. It is read-only and text only, and it shows spoilers. Run it by hand
with `uv run python -m generated_adventures.mcp_desk`. It runs as a module, not
a console script: on Windows a running `.exe` launcher is locked, and `uv run`
fails to reinstall the project after a version bump while the desk is open.

```
src/generated_adventures/
  core/              game engine: state, generation, prompts, media, model backends
    generation/      LLM steps: scenarios, characters, scenes, actions, players, gm, recap
    knowledge/       the story knowledge graph and its rules
  webapp/            NiceGUI UI and the service layer it calls
  image_server.py    optional local image server
  mcp_desk.py        the GM's desk: MCP tools for debugging games and eval runs
tests/
scripts/             benchmark_images.py; eval_*.py: the LLM evaluation
docs/
```

## License

The code is licensed under [Apache 2.0](LICENSE).

Third-party components keep their own licenses:

- **Model weights.** FLUX 3 Image Klein is released under the FLUX Kommunity
  License, which allows free commercial use only below a revenue threshold.
  Check each model's license before using it or its outputs commercially.
- **Local narration.** The optional `local-tts` dependency group installs
  Kokoro, which uses `phonemizer` and espeak-ng, both GPL-3.0. They are installed
  as separate packages and not distributed with this repository; if you bundle
  them into an application you distribute, GPL terms apply to that bundle.
  Cloud-only setups (`--no-group local-tts`) don't install them.
