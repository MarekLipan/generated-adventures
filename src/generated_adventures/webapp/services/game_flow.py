"""Service layer orchestrating game and generation logic for the UI components.

Purpose:
- Provide thin async wrappers around core.generation and core.game functions
  so UI components depend on this service instead of core modules directly.
- Offer helper accessors for game state.
"""

from __future__ import annotations

import asyncio
import pathlib

from generated_adventures.core import (
    chair,
    game,
    game_log,
    llm,
    media,
    persistence,
    prompts,
)
from generated_adventures.core.generation import characters, players, recap, scenarios
from generated_adventures.core.knowledge import sample
from generated_adventures.core.knowledge.graph import WorldGraph
from generated_adventures.core.knowledge.view import (
    LogLine,
    party_map_text,
    turn_log_lines,
)
from generated_adventures.core.models import (
    Character,
    Game,
    GeneratedArchetype,
    HeroAge,
    RecapResponse,
    ScenarioTemplate,
    Scene,
    TableTalk,
)
from generated_adventures.core.names import npc_names_match

# Where uploaded player photos are stored (served at /static/photos/...).

# --- Scenario management ----------------------------------------------------------


async def get_scenario_pool() -> list[ScenarioTemplate]:
    """Load all available scenario templates."""
    return persistence.load_all_scenario_templates()


def scenario_theme_options() -> dict[str, str]:
    """{key: label} genre choices for the scenario picker."""
    return prompts.scenario_theme_options()


def hero_age_options() -> dict[str, str]:
    """{key: label} choices for a hero's apparent age."""
    return prompts.hero_age_options()


def scenario_scale_options() -> dict[str, str]:
    """{key: label} stakes/scale choices for the scenario picker."""
    return prompts.scenario_scale_options()


async def generate_new_scenario(
    theme: str = "any", scale: str = "any", game_id: str | None = None
) -> ScenarioTemplate:
    """Generate a new scenario template, optionally steered to a genre and scale.

    Returns the newly created ScenarioTemplate.
    """
    # Load all existing scenarios for contrast
    existing_scenarios = persistence.load_all_scenario_templates()

    # Generate new scenario
    with game_log.for_game(game_id):
        new_scenario = await scenarios.generate_scenario_template(
            existing_scenarios, theme=theme, scale=scale, avoid_names=_used_names()
        )

    # Save it
    persistence.save_scenario_template(new_scenario)

    return new_scenario


def select_scenario(game_id: str, scenario_id: str) -> None:
    """Select a scenario template for the game."""
    game.select_scenario_for_game(game_id, scenario_id)


def set_art_style(game_id: str, art_style: str) -> None:
    """Set the visual art style for the game."""
    game.set_art_style(game_id, art_style)


def get_scenario_for_game(game_id: str) -> ScenarioTemplate | None:
    """Get the scenario template for a game."""
    return game.get_scenario_from_game(game_id)


async def generate_opening_scene(game_id: str) -> None:
    with game_log.for_game(game_id):
        await game.generate_opening_scene(game_id)


# --- Game state access ------------------------------------------------------------


def create_new_game(players: int, ai_companions: int = 0) -> str:
    return game.create_new_game(players, ai_companions)


def get_game_state(game_id: str) -> Game | None:
    return game.get_game_state(game_id)


# --- Characters ------------------------------------------------------------------


def add_character(game_id: str, character: Character) -> None:
    game.add_character_to_game(game_id, character)


# --- Archetypes & photo-based heroes ----------------------------------------------


def _used_names() -> list[str]:
    """Names already used by saved scenarios and games (characters, NPCs, places),
    so new generations can avoid repeating them across adventures. Best-effort."""
    names: set[str] = set()
    try:
        for tpl in persistence.load_all_scenario_templates():
            names.update(tpl.character_names)
    except Exception:  # noqa: BLE001 - name de-dup is best-effort, never fatal
        pass
    try:
        for gid, _name, _summary in persistence.list_saved_games():
            g = persistence.load_game(gid)
            if not g:
                continue
            names.update(c.name for c in g.characters if c.name)
            names.update(
                a.name
                for a in g.assets.values()
                if getattr(a, "type", None) == "npc" and a.name
            )
    except Exception:  # noqa: BLE001
        pass
    return sorted(n for n in names if n and n.strip())


async def generate_archetypes(
    scenario_name: str,
    scenario_details: str | None = None,
    num_archetypes: int = 5,
    scale: str = "any",
    game_id: str | None = None,
) -> list[GeneratedArchetype]:
    """Generate scenario-tailored hero archetypes for players to pick from."""
    with game_log.for_game(game_id):
        return await characters.generate_archetypes(
            scenario_name=scenario_name,
            scenario_details=scenario_details,
            num_archetypes=num_archetypes,
            scale=scale,
        )


def save_player_photo(
    game_id: str, player_index: int, content: bytes, suffix: str = ".jpg"
) -> pathlib.Path:
    """Persist an uploaded player photo and return its file path.

    Stored under <media>/photos/<game_id>/player_<index>.<ext> so it is
    both usable as a generation reference and servable to the UI.
    """
    game_photo_dir = media.PHOTO_DIR / game_id
    game_photo_dir.mkdir(parents=True, exist_ok=True)
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    photo_path = game_photo_dir / f"player_{player_index}{ext}"
    photo_path.write_bytes(content)
    return photo_path


async def generate_hero(
    game_id: str,
    scenario_name: str,
    archetype: GeneratedArchetype,
    art_style: str,
    player_index: int,
    scenario_details: str | None = None,
    photo_path: pathlib.Path | None = None,
    custom_name: str | None = None,
    gender: str = "unspecified",
    scale: str = "any",
    age: HeroAge = "unspecified",
) -> Character:
    """Generate a single hero (lore + portrait) from a chosen archetype."""
    with game_log.for_game(game_id):
        return await characters.generate_hero(
            game_id=game_id,
            scenario_name=scenario_name,
            scenario_details=scenario_details,
            archetype=archetype,
            art_style=art_style,
            player_index=player_index,
            photo_path=photo_path,
            custom_name=custom_name,
            gender=gender,
            age=age,
            avoid_names=_used_names(),
            scale=scale,
        )


# --- Scenes / Adventure Loop ------------------------------------------------------


def get_current_scene(game_id: str) -> Scene | None:
    return game.get_current_scene(game_id)


class TurnTaken(Exception):
    """The scene a turn answered is no longer the current one: someone else (a
    second tab, or a player at the MCP seat) already played it."""


# One turn at a time per game, from the browser or the MCP seat.
_turn_locks: dict[str, asyncio.Lock] = {}


async def advance_scene(
    game_id: str, player_action: str, answering: int
) -> Scene | None:
    """Play the party's action as the answer to scene ``answering``; raises
    TurnTaken when that scene has already been answered."""
    async with _turn_locks.setdefault(game_id, asyncio.Lock()):
        current = game.get_current_scene(game_id)
        if current is None or current.id != answering:
            raise TurnTaken(
                f"Scene {answering} was already answered; the story is at scene "
                f"{current.id if current else 0}."
            )
        with game_log.for_game(game_id):
            return await game.advance_scene(game_id, player_action)


def prompt_targets(game_id: str) -> list[str]:
    """The heroes the current prompt is for. There is no faceless "party" actor:
    without a target the whole party acts, each hero for itself."""
    state = game.get_game_state(game_id)
    scene = game.get_current_scene(game_id)
    prompt = scene.prompt if scene else None
    targets = [t for t in (prompt.target_characters or []) if t] if prompt else []
    if not targets and prompt and prompt.target_character:
        targets = [prompt.target_character]
    return targets or [c.name for c in (state.characters if state else [])] or ["You"]


def party_action(prompt_type: str, targets: list[str], moves: dict[str, str]) -> str:
    """The heroes' moves as the one action the game master answers: a party
    choice is the option itself, several heroes are "Name: move, Name: move", and
    a single hero's line of dialogue is quoted."""
    if prompt_type == "party_choice":
        return next(iter(moves.values()), "")
    if len(targets) > 1:
        return ", ".join(f"{t}: {moves[t]}" for t in targets if moves.get(t))
    move = moves.get(targets[0], "")
    return f'"{move}"' if prompt_type == "dialogue" and move else move


def ai_heroes(game_id: str, targets: list[str]) -> list[str]:
    """The prompt's targets that are AI companions."""
    state = game.get_game_state(game_id)
    return [t for t in targets if state and game.ai_hero(state, t)]


# An AI companion's move belongs to the game, not to a browser tab: a reloaded
# page or a second tab waits for the same move instead of starting another, and
# a question for a person waits here until any open page answers it.
_moves: dict[tuple[str, int, str], asyncio.Task[str | None]] = {}
_waiting: dict[tuple[str, int, int], asyncio.Future[str]] = {}


async def ai_move(game_id: str, hero_name: str) -> str | None:
    """An AI companion's answer to the current prompt. It may first ask the game
    master or talk to the party; a person answers through answer_person."""
    task = start_ai_move(game_id, hero_name)
    return await asyncio.shield(task) if task else None


def start_ai_move(game_id: str, hero_name: str) -> asyncio.Task[str | None] | None:
    """Start an AI companion's move without waiting for it, or find the one
    already under way."""
    scene = game.get_current_scene(game_id)
    if scene is None:
        return None
    key = (game_id, scene.id, hero_name)
    task = _moves.get(key)
    if task is None or (task.done() and task.exception() is not None):
        task = asyncio.create_task(_ai_move(game_id, hero_name))
        _moves[key] = task
    return task


def ai_move_status(game_id: str, hero_name: str) -> str | None:
    """The finished move of an AI companion on the current scene; None while it
    is still deciding or hasn't started."""
    scene = game.get_current_scene(game_id)
    task = _moves.get((game_id, scene.id, hero_name)) if scene else None
    if task is None or not task.done() or task.exception() is not None:
        return None
    return task.result()


def waiting_questions(game_id: str) -> list[int]:
    """Table talk entries on the current scene waiting for a person's answer."""
    scene = game.get_current_scene(game_id)
    if scene is None:
        return []
    return [
        i
        for i in range(len(scene.table_talk))
        if waiting_for_person(game_id, scene.id, i)
    ]


async def _ai_move(game_id: str, hero_name: str) -> str | None:
    async def ask_person(speaker: str, hero: str, message: str) -> str:
        scene = game.get_current_scene(game_id)
        assert scene is not None
        key = (game_id, scene.id, len(scene.table_talk) - 1)
        _waiting[key] = asyncio.get_running_loop().create_future()
        try:
            return await _waiting[key]
        finally:
            del _waiting[key]

    with game_log.for_game(game_id):
        return await game.ai_move(game_id, hero_name, ask_person)


def waiting_for_person(game_id: str, scene_id: int, index: int) -> bool:
    """Whether table talk entry ``index`` waits for a person's answer."""
    return (game_id, scene_id, index) in _waiting


def answer_person(game_id: str, scene_id: int, index: int, answer: str) -> None:
    """A person answers what an AI companion said to their hero."""
    waiting = _waiting.get((game_id, scene_id, index))
    if waiting is not None and not waiting.done():
        waiting.set_result(answer.strip() or "(no answer)")


async def ask_game_master(game_id: str, hero_name: str, question: str) -> str:
    """A hero's question to the game master; uses one of the hero's questions."""
    with game_log.for_game(game_id):
        return await game.ask_game_master(game_id, hero_name, question)


async def talk_to_companion(
    game_id: str, speaker: str, companion: str, message: str
) -> str:
    """A person's hero speaks to an AI companion, which answers once."""
    with game_log.for_game(game_id):
        return await game.talk_to_companion(game_id, speaker, companion, message)


# --- Story graph (debug viewer) and story map -----------------------------------------


def get_story_graph(game_id: str) -> tuple[WorldGraph, int] | None:
    """A game's knowledge graph and its scene count, loading the save if needed."""
    game_state = game.get_game_state(game_id) or game.load_game(game_id)
    if game_state is None:
        return None
    return game_state.world_graph, len(game_state.scenes)


def get_turn_log(game_id: str, scene_id: int) -> list[LogLine]:
    """What one scene did to a game's story graph, for the viewer's turn log."""
    game_state = game.get_game_state(game_id) or game.load_game(game_id)
    if game_state is None:
        return []
    scene = next((s for s in game_state.scenes if s.id == scene_id), None)
    if scene is None:
        return []
    return turn_log_lines(
        scene.summary,
        scene.graph_log,
        scene.world_state,
        scene.action_check,
        scene.gm_rolls,
    )


def get_story_map_portraits(game_id: str) -> dict[str, str]:
    """An image URL per graph node for the players' story map: NPC portraits and
    item pictures matched by name, and for each place the picture of the latest
    scene set there."""
    game_state = game.get_game_state(game_id) or game.load_game(game_id)
    if game_state is None:
        return {}
    scene_at: dict[str, str] = {}
    for scene in game_state.scenes:
        place = scene.location_reference
        if place and scene.image_path:
            scene_at[place.location_id] = scene.image_path
    assets = list(game_state.assets.values())
    portraits: dict[str, str] = {}
    for node in game_state.world_graph.nodes.values():
        names = [node.name, *node.aliases]
        image = None
        if node.type in ("npc", "item"):
            kind = "npc" if node.type == "npc" else "object"
            image = next(
                (
                    a.image_path
                    for a in assets
                    if a.type == kind and any(npc_names_match(n, a.name) for n in names)
                ),
                None,
            )
        elif node.type == "location":
            image = scene_at.get(node.id)
        if image:
            portraits[node.id] = image
    return portraits


def get_sample_story_graph() -> tuple[WorldGraph, int]:
    """The hand-written sample adventure, for trying the viewer without a game."""
    return sample.sample_graph(), sample.CURRENT_SCENE


# --- Game persistence -------------------------------------------------------------


def load_game(game_id: str) -> Game | None:
    """Load a saved game from disk into memory."""
    return game.load_game(game_id)


def open_game(game_id: str) -> Game | None:
    """The game in memory, or loaded from disk if no one has it open."""
    return game.get_game_state(game_id) or game.load_game(game_id)


def party_view(game_id: str) -> tuple[str, list[str]] | None:
    """What every player may see beside the scene: the story map as text (only
    what the party has found) and the party's character sheets."""
    state = game.get_game_state(game_id)
    if state is None or not state.scenes:
        return None
    story_map = party_map_text(state.world_graph, state.scenes[-1].id)
    return story_map, [players.character_sheet(c) for c in state.characters]


def format_table_talk(entries: list[TableTalk]) -> str:
    return prompts.format_table_talk(entries)


def list_saved_games() -> list[tuple[str, str, str]]:
    """Return list of (game_id, scenario_name, summary) for all saved games."""
    return persistence.list_saved_games()


async def generate_scene_recap(
    game_id: str,
    scenario_name: str,
    scenes: list[Scene],
    characters: list[Character],
    current_scene_index: int,
) -> RecapResponse:
    """Recap the adventure up to the current scene for returning players."""
    with game_log.for_game(game_id):
        return await recap.generate_scene_recap(
            game_id=game_id,
            scenario_name=scenario_name,
            scenes=scenes,
            characters=characters,
            current_scene_index=current_scene_index,
        )


async def generate_recap_voiceover(
    game_id: str, scene_id: int, recap_text: str
) -> pathlib.Path | None:
    """Narrate a recap; returns the audio file, or None if narration is unavailable."""
    return await media.generate_recap_voiceover(game_id, scene_id, recap_text)


# --- The game master's chair -------------------------------------------------------


def gm_chair() -> chair.Chair:
    """Where an outside agent sits to be the game master (see core/chair.py)."""
    return chair.GAME_MASTER


def agent_is_game_master() -> bool:
    """Whether an agent sits in the game master's chair right now."""
    return chair.GAME_MASTER.occupied()


# --- Failures ---------------------------------------------------------------------


def failure_hint(error: Exception) -> str | None:
    """What a known text-model failure means for the players; None for anything else,
    which is a bug in the game."""
    if isinstance(error, chair.ChairEmptied):
        return (
            "The agent in the game master's chair stopped answering. Nothing was "
            "lost: try again, and the built-in game master takes over."
        )
    if isinstance(error, llm.ModelUnavailableError):
        return (
            "The AI service is turning requests away right now. That's on its side, "
            "not the game's. Nothing was lost: wait a few minutes, then try again."
        )
    if isinstance(error, llm.GenerationError):
        return (
            "The AI kept sending back replies the game can't use. Nothing was lost, "
            "so you can try again."
        )
    return None
