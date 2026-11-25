# Generated Adventures

A browser RPG where an LLM is the game master, with locally generated images and
narration. Overview in [README.md](README.md), structure and rules in
[docs/architecture.md](docs/architecture.md), the story knowledge graph in
[docs/knowledge-graph.md](docs/knowledge-graph.md).

## Keep the code neat

- Keep one way of doing each thing. When one option proves better in most cases,
  keep it and delete the others, with their settings, branches and docs, instead
  of leaving them behind a switch.
- Add a setting, fallback or alternative code path only when it is really needed
  (different hardware, privacy, a measured trade-off). "Might be useful" is not
  enough.
- Experiments and comparisons live outside the application code: in scripts, in
  tests, or in a git commit or tag to compare against.
- When a change makes code, settings or docs unused, remove them in the same
  change.
- When a change alters something the docs describe (README, `docs/`,
  `CLAUDE.md`, `.env.example`), update those docs in the same change.

## Checks

CI runs these; all must pass:

```bash
uv sync --locked
uv run ruff format --check .   # also formats Python blocks in Markdown
uv run ruff check .
uv run lint-imports            # the architecture rules in pyproject.toml
uv run pyrefly check
uv run pytest                  # live tests are opt-in: pytest -m live
```

## Versions and commits

- Keep commits small: one finished, checked step each.
- A commit that changes how the game behaves bumps `version` in
  `pyproject.toml`: the minor number for a new feature or a change that breaks
  old saves, the patch number for a fix. Docs, tests, scripts and CI alone don't
  bump it.
- After a bump, run `uv lock` so `uv sync --locked` still passes, and tag the
  commit `vX.Y.Z`.

## Rules

- Player photos are sensitive and never leave the machine: they only go to the
  local image model. Calls to Gemini are text only.
- Model calls go through the existing factories (`core/llm.py`,
  `core/image_backends.py`, `core/tts_backends.py`), not direct SDK calls.
- `core` never imports `webapp`; UI components reach the engine through
  `webapp/services/game_flow.py`.
- Every text call names its role (`text_agent(..., role=...)`). Only the game
  master knows the plot: a player's call (an AI companion's) gets none of it and
  never reaches the game master's chair.
- Generated data (`data/`: saves, media, logs) is not committed.
