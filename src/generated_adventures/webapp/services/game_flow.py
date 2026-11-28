"""Service layer orchestrating game and generation logic for the UI components.

Purpose:
- Provide thin async wrappers around core.generation and core.game functions
  so UI components depend on this service instead of core modules directly.
- Offer helper accessors for game state.
"""

from __future__ import annotations

import asyncio
import logging
import pathlib
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import cast

from generated_adventures.core import (
    chair,
    claude_code,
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
    GameMasterBy,
    GeneratedArchetype,
    HeroAge,
    PlayedBy,
    RecapResponse,
    ScenarioTemplate,
    Scene,
    TableTalk,
)
from generated_adventures.core.names import names_match, npc_names_match

logger = logging.getLogger(__name__)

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


def create_new_game(
    players: int,
    ai_companions: int = 0,
    agent_heroes: int = 0,
    game_master: GameMasterBy = "built-in",
    claude_heroes: int = 0,
) -> str:
    return game.create_new_game(
        players, ai_companions, agent_heroes, game_master, claude_heroes
    )


def get_game_state(game_id: str) -> Game | None:
    return game.get_game_state(game_id)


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


async def write_hero(
    game_id: str,
    seat: int,
    archetype: GeneratedArchetype,
    gender: str,
    age: HeroAge,
    name: str | None = None,
    photo_path: pathlib.Path | None = None,
) -> Character:
    """The game master writes the hero of ``seat`` from an archetype, and its
    portrait is painted (like the person in ``photo_path``, when given)."""
    state = _state(game_id)
    scenario = game.get_scenario_from_game(game_id)
    with game_log.for_game(game_id):
        return await characters.generate_hero(
            game_id=game_id,
            scenario_name=scenario.name if scenario else "",
            scenario_details=scenario.dm_notes if scenario else None,
            archetype=archetype,
            art_style=state.art_style,
            player_index=seat,
            photo_path=photo_path,
            custom_name=name,
            gender=gender,
            age=age,
            avoid_names=_used_names(),
            scale=(scenario.scale if scenario else "") or "any",
        )


# --- Choosing the heroes ------------------------------------------------------------
#
# The game master offers archetypes for the scenario, a few more than the party
# has heroes, and each hero is written from one. The person setting up the game
# chooses for the people's seats, and for any other seat they like; a seat they
# leave to its player is chosen by that player from what is left once they are
# done: by the game's AI player, or by an agent at its seat (mcp_seat). At a
# table without people, every seat's player chooses. A hero chosen that way is
# written without a preview, and the agent who chose it sits in its seat.

GENDERS = ("male", "female", "nonbinary")
AI_CHOICE_TRIES = 3  # an agent may take the AI player's pick while it decides


@dataclass
class Choice:
    """What a seat's player chose; the game master writes the hero from it."""

    archetype: GeneratedArchetype
    gender: str
    age: HeroAge
    name: str | None = None
    holder: str | None = None  # the agent who chose it, who sits in the seat


@dataclass
class Casting:
    archetypes: list[GeneratedArchetype]
    heroes: dict[int, str] = field(default_factory=dict)  # seat -> its hero
    theirs: set[int] = field(default_factory=set)  # seats their players choose
    choices: dict[int, Choice] = field(default_factory=dict)
    making: dict[int, asyncio.Task[None]] = field(default_factory=dict)
    open: bool = False  # the person is done: the players choose
    ai_choosing: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class SeatStatus:
    """Where a seat left to its player stands, for the page and the seats."""

    seat: int
    played_by: PlayedBy
    state: str  # "waiting", "writing", "failed" or "done"
    text: str  # the hero, the archetype chosen, or why it failed
    holder: str | None = None  # the agent who chose


_castings: dict[str, Casting] = {}


async def offer_archetypes(game_id: str) -> list[GeneratedArchetype]:
    """The game master's archetypes for the game's scenario; the choosing of
    heroes begins. Without people at the table, every seat's player chooses.
    Heroes already saved keep their seats (choosing that a restart of the app
    cut off goes on), and only the seats without one are chosen."""
    state = _state(game_id)
    scenario = game.get_scenario_from_game(game_id)
    with game_log.for_game(game_id):
        archetypes = await characters.generate_archetypes(
            scenario_name=scenario.name if scenario else "",
            scenario_details=scenario.dm_notes if scenario else None,
            num_archetypes=max(5, state.heroes + 2),
            scale=(scenario.scale if scenario else "") or "any",
        )
    casting = _castings[game_id] = Casting(archetypes, heroes=_saved_seats(state))
    if state.players == 0:
        casting.theirs = set(range(1, state.heroes + 1)) - casting.heroes.keys()
    return archetypes


def heroes_left_unchosen(game_id: str) -> bool:
    """Whether a game stopped while its heroes were chosen: some are saved, the
    party isn't full, and its choosing is no longer under way."""
    state = game.get_game_state(game_id)
    return (
        state is not None
        and not state.scenes
        and not choosing_heroes(game_id)
        and 0 < len(state.characters) < state.heroes
    )


def _saved_seats(state: Game) -> dict[int, str]:
    """The seats of the heroes saved so far. They are saved in the order they
    were written, so each fills the first free seat of whoever plays it."""
    seats: dict[int, str] = {}
    for hero in state.characters:
        seat = next(
            (
                s
                for s in range(1, state.heroes + 1)
                if s not in seats and state.played_by_at(s) == hero.played_by
            ),
            None,
        )
        if seat is not None:
            seats[seat] = hero.name
    return seats


def choosing_heroes(game_id: str) -> bool:
    """Whether the game's heroes are being chosen."""
    return game_id in _castings


def archetypes_left(game_id: str) -> list[GeneratedArchetype]:
    """The archetypes no hero has been made from or chosen yet."""
    casting = _castings.get(game_id)
    if casting is None:
        return []
    taken = {c.archetype for c in _state(game_id).characters}
    taken |= {choice.archetype.name for choice in casting.choices.values()}
    return [a for a in casting.archetypes if a.name not in taken]


def next_seat_to_choose(game_id: str) -> int | None:
    """The next seat whose hero the person setting up the game chooses."""
    casting = _castings.get(game_id)
    if casting is None:
        return None
    return next(
        (
            seat
            for seat in range(1, _state(game_id).heroes + 1)
            if seat not in casting.heroes and seat not in casting.theirs
        ),
        None,
    )


def let_choose(game_id: str, seat: int) -> None:
    """Leave ``seat`` to its player, the game's AI player or an agent."""
    if _state(game_id).played_by_at(seat) == "person":
        raise ValueError("A person's hero is chosen by the person")
    _castings[game_id].theirs.add(seat)


def choose_for(game_id: str, seat: int) -> None:
    """The person takes back a seat whose player hasn't chosen, or whose hero
    couldn't be written."""
    casting = _castings[game_id]
    task = casting.making.get(seat)
    if seat in casting.heroes or (task is not None and not task.done()):
        raise ValueError("That hero is already being written")
    casting.theirs.discard(seat)
    casting.choices.pop(seat, None)
    casting.making.pop(seat, None)


def cast_hero(game_id: str, seat: int, hero: Character) -> None:
    """``hero`` is ``seat``'s, played by whoever plays that seat. Once every
    seat has its hero, the party stands in seat order."""
    state = _state(game_id)
    hero.played_by = state.played_by_at(seat)
    if hero.played_by == "claude":  # it remembers choosing
        hero.conversation = _claude_conversations.pop((game_id, seat), None)
    game.add_character_to_game(game_id, hero)
    casting = _castings.get(game_id)
    if casting is None:
        return
    casting.heroes[seat] = hero.name
    if len(casting.heroes) == state.heroes:
        seat_of = {name: s for s, name in casting.heroes.items()}
        state.characters.sort(key=lambda c: seat_of.get(c.name, 0))
        persistence.save_game(state)
        del _castings[game_id]


def open_choosing(game_id: str) -> None:
    """The person is done: the seats left to their players are chosen now, the
    AI player's at once, the agents' when they come."""
    casting = _castings.get(game_id)
    if casting is None:
        return
    casting.open = True
    state = _state(game_id)
    for seat in sorted(casting.theirs):
        if state.played_by_at(seat) == "ai" and seat not in casting.making:
            _make_hero(game_id, seat)
        elif state.played_by_at(seat) == "claude":
            summon_claude(game_id, seat)


def choose_hero(
    game_id: str,
    holder: str,
    archetype: str,
    gender: str,
    age: str,
    name: str | None = None,
) -> str:
    """An agent (``holder``) chooses the hero of a free agent's seat from the
    archetypes left; the game master writes it, and the agent sits in its seat.
    Returns the archetype's name. Raises ValueError for a choice that doesn't fit."""
    casting = _castings.get(game_id)
    state = _state(game_id)
    if casting is None:
        raise ValueError("This table's heroes aren't being chosen")
    if not casting.open:
        raise ValueError("The host is still choosing heroes; look again soon")
    claude = _claude_tokens.get(holder)
    if claude is not None:  # Claude, summoned for its own seat
        mine = claude[1] if claude[0] == game_id else 0
        seat = mine if mine in casting.theirs and mine not in casting.choices else None
    else:
        seat = next(
            (
                s
                for s in sorted(casting.theirs)
                if state.played_by_at(s) == "agent" and s not in casting.choices
            ),
            None,
        )
    if seat is None:
        raise ValueError("No agent's hero is left to choose at this table")
    left = archetypes_left(game_id)
    picked = next((a for a in left if npc_names_match(a.name, archetype)), None)
    if picked is None:
        raise ValueError(
            f"No archetype {archetype!r} is left; choose one of: "
            + "; ".join(a.name for a in left)
        )
    if gender not in GENDERS:
        raise ValueError(f"gender is one of: {', '.join(GENDERS)}")
    ages = prompts.hero_age_options()
    if age not in ages:
        raise ValueError(f"age is one of: {', '.join(ages)}")
    name = (name or "").strip() or None
    casting.choices[seat] = Choice(picked, gender, cast(HeroAge, age), name, holder)
    _make_hero(game_id, seat)
    return picked.name


def heroes_to_choose(game_id: str, holder: str | None = None) -> int:
    """How many agents' heroes wait for an agent to choose them now; for a run
    of Claude (``holder``), whether its own seat waits for its choice."""
    claude = _claude_tokens.get(holder or "")
    if claude is not None:
        return int(claude[0] == game_id and _claude_work(*claude) == ("choose",))
    casting = _castings.get(game_id)
    if casting is None or not casting.open:
        return 0
    state = _state(game_id)
    return sum(
        1
        for s in casting.theirs
        if state.played_by_at(s) == "agent" and s not in casting.choices
    )


def retry_hero(game_id: str, seat: int) -> None:
    """Try again a hero that couldn't be chosen or written."""
    casting = _castings.get(game_id)
    task = casting.making.get(seat) if casting else None
    if task is not None and task.done() and task.exception() is not None:
        _make_hero(game_id, seat)
    elif task is None:  # Claude couldn't choose
        _claude_failed.pop((game_id, seat), None)
        summon_claude(game_id, seat)


def seats_left_to_players(game_id: str) -> list[SeatStatus]:
    """The seats their players choose, in seat order, and where each stands."""
    casting = _castings.get(game_id)
    if casting is None:
        return []
    state = _state(game_id)
    statuses = []
    for seat in sorted(casting.theirs):
        by = state.played_by_at(seat)
        choice = casting.choices.get(seat)
        holder = choice.holder if choice else None
        task = casting.making.get(seat)
        error = task.exception() if task is not None and task.done() else None
        if seat in casting.heroes:
            status = SeatStatus(seat, by, "done", casting.heroes[seat])
        elif error is not None:
            hint = failure_hint(error) or "Something went wrong."
            status = SeatStatus(seat, by, "failed", hint, holder)
        elif task is not None:  # without a choice yet, the AI player decides
            status = SeatStatus(
                seat, by, "writing", choice.archetype.name if choice else "", holder
            )
        elif (failed := _claude_failure_at(game_id, seat)) is not None:
            status = SeatStatus(seat, by, "failed", failed)
        else:
            status = SeatStatus(seat, by, "waiting", "")
        statuses.append(status)
    return statuses


def _make_hero(game_id: str, seat: int) -> None:
    casting = _castings[game_id]
    casting.making[seat] = asyncio.create_task(_write_chosen_hero(game_id, seat))


async def _write_chosen_hero(game_id: str, seat: int) -> None:
    casting = _castings[game_id]
    choice = casting.choices.get(seat)
    if choice is None:  # the AI player chooses, one seat at a time
        async with casting.ai_choosing:
            choice = await _ai_choice(game_id, casting)
            casting.choices[seat] = choice
    hero = await write_hero(
        game_id, seat, choice.archetype, choice.gender, choice.age, choice.name
    )
    if choice.holder is not None and choice.holder not in _claude_tokens:
        _seats[(game_id, hero.name)] = (choice.holder, time.monotonic())
    cast_hero(game_id, seat, hero)


async def _ai_choice(game_id: str, casting: Casting) -> Choice:
    """The AI player's choice from what is left; again if an agent took it
    while it decided."""
    tries = 0
    while True:
        left = archetypes_left(game_id) or casting.archetypes
        with game_log.for_game(game_id):
            archetype, picked = await game.ai_choose_hero(game_id, left)
        tries += 1
        if archetype in archetypes_left(game_id) or tries == AI_CHOICE_TRIES:
            return Choice(archetype, picked.gender, picked.age)


def _state(game_id: str) -> Game:
    state = game.get_game_state(game_id)
    if state is None:
        raise ValueError(f"No game with id {game_id}")
    return state


# --- Scenes / Adventure Loop ------------------------------------------------------


def get_current_scene(game_id: str) -> Scene | None:
    return game.get_current_scene(game_id)


class TurnTaken(Exception):
    """The scene a move answered is no longer the current one, or its turn is
    already being played."""


# One turn at a time per game.
_turn_locks: dict[str, asyncio.Lock] = {}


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


def played_by(game_id: str, hero: str) -> PlayedBy | None:
    """Who plays a hero: a person, the game's AI player or an agent."""
    state = game.get_game_state(game_id)
    found = game.find_hero(state, hero) if state else None
    return found.played_by if found else None


def ai_heroes(game_id: str, targets: list[str]) -> list[str]:
    """The prompt's targets that the game's AI player plays."""
    state = game.get_game_state(game_id)
    return [t for t in targets if state and game.ai_hero(state, t)]


# --- The turn: every hero's move, from wherever the hero is played ---------------
#
# A turn waits for a move from every hero the prompt is for: a person's from the
# browser, an agent's from its seat (mcp_seat), an AI companion's from the game's
# AI player, which starts once someone is at the table. A party choice needs one
# answer. The last move in plays the turn; but when people are at the table and
# someone else moved too, it waits for a person to go on (play_turn), so they can
# hear the scene out and read the moves. It plays as a task that belongs to the
# game, so every page and agent watching sees it end, and the moves stay for a
# retry if writing the next scene fails. Nothing here waits for a browser tab.


@dataclass
class Turn:
    scene: int
    moves: dict[str, str] = field(default_factory=dict)
    playing: asyncio.Task[Scene | None] | None = None


_turns: dict[str, Turn] = {}


def _turn(game_id: str) -> Turn | None:
    scene = game.get_current_scene(game_id)
    if scene is None:
        return None
    turn = _turns.get(game_id)
    if turn is None or turn.scene != scene.id:
        turn = _turns[game_id] = Turn(scene.id)
    return turn


def open_turn(game_id: str) -> None:
    """Let the game's AI player start on the moves of the current prompt. Safe to
    call again: a move under way is not started twice.

    Whoever is at the table calls it: a page showing the scene, an agent looking
    or moving. A party of AI companions alone so plays on while someone watches,
    and pauses when nobody does, instead of spending the text model unseen."""
    scene = game.get_current_scene(game_id)
    state = game.get_game_state(game_id)
    if scene is None or state is None or scene.game_status != "ongoing":
        return
    targets = prompt_targets(game_id)
    if _kind(scene) == "party_choice":
        # The people and agents choose, else Claude; an AI companion only alone.
        ai_alone = all(c.played_by == "ai" for c in state.characters)
        targets = targets[:1] if ai_alone else []
    for name in ai_heroes(game_id, targets):
        start_ai_move(game_id, name)
    for seat in range(1, state.heroes + 1):
        if state.played_by_at(seat) == "claude":
            summon_claude(game_id, seat)


def give_moves(game_id: str, scene_id: int, moves: dict[str, str]) -> None:
    """Moves for some of the prompt's heroes, as the answer to scene
    ``scene_id``. A party choice is one move, an option of the prompt. The last
    move needed plays the turn. Raises TurnTaken when that scene is no longer
    open, ValueError for a move that doesn't fit."""
    turn = _turn(game_id)
    scene = game.get_current_scene(game_id)
    if turn is None or scene is None or turn.scene != scene_id:
        raise TurnTaken(
            f"Scene {scene_id} was already answered; the story is at scene "
            f"{scene.id if scene else 0}."
        )
    if turn.playing is not None and not _failed(turn):
        raise TurnTaken(f"Scene {scene_id}'s turn is already being played.")
    targets = prompt_targets(game_id)
    if _kind(scene) == "party_choice":
        options = scene.prompt.options if scene.prompt else None
        choice = next((m.strip() for m in moves.values() if m.strip()), "")
        picked = next(
            (o for o in options or [] if o.casefold() == choice.casefold()), None
        )
        if options and picked is None:
            raise ValueError("Choose one of: " + "; ".join(options))
        turn.moves = {targets[0]: picked or choice}
    else:
        for name, move in moves.items():
            target = next((t for t in targets if names_match(t, name)), None)
            if target is None:
                raise ValueError(f"The prompt is for {', '.join(targets)}, not {name}")
            if move.strip():
                turn.moves[target] = move.strip()
    if _kind(scene) == "party_choice" or all(t in turn.moves for t in targets):
        if not _people_go_on(game_id, targets):
            _play(game_id, turn, _kind(scene), targets)
    else:
        open_turn(game_id)  # the AI companions may not have started yet


def _people_go_on(game_id: str, targets: list[str]) -> bool:
    """Whether a turn with every move in waits for a person to go on: people
    are at the table, and not all of its moves are theirs. A party choice
    with people there is made by one of the party, for all of it."""
    state = game.get_game_state(game_id)
    people = any(c.played_by == "person" for c in state.characters) if state else False
    return people and any(played_by(game_id, t) != "person" for t in targets)


def turn_ready(game_id: str) -> bool:
    """Whether every move is in and the turn waits for a person to go on."""
    turn = _turn(game_id)
    return bool(
        turn and turn.moves and turn.playing is None and not missing_moves(game_id)
    )


def play_turn(game_id: str, scene_id: int) -> None:
    """A person goes on to the next scene, once every move is in."""
    turn = _turn(game_id)
    scene = game.get_current_scene(game_id)
    if turn and scene and turn.scene == scene_id and turn_ready(game_id):
        _play(game_id, turn, _kind(scene), prompt_targets(game_id))


def retry_turn(game_id: str) -> None:
    """Play again a turn whose next scene failed, with the same moves."""
    turn = _turn(game_id)
    scene = game.get_current_scene(game_id)
    if turn is not None and scene is not None and _failed(turn):
        _play(game_id, turn, _kind(scene), prompt_targets(game_id))


def missing_moves(game_id: str) -> list[str]:
    """The prompt's heroes whose move the turn still waits for."""
    turn = _turn(game_id)
    scene = game.get_current_scene(game_id)
    if turn is None or scene is None or turn.playing is not None:
        return []
    targets = prompt_targets(game_id)
    if _kind(scene) == "party_choice":
        return [] if turn.moves else targets[:1]
    return [t for t in targets if t not in turn.moves]


def given_move(game_id: str, hero: str) -> str | None:
    """The move a hero has given in the current turn, if any."""
    turn = _turn(game_id)
    return turn.moves.get(hero) if turn else None


def turn_playing(game_id: str) -> bool:
    """Whether the next scene is being written right now."""
    turn = _turn(game_id)
    return bool(turn and turn.playing and not turn.playing.done())


def turn_error(game_id: str) -> BaseException | None:
    """Why writing the next scene failed, if it did; retry_turn tries again."""
    turn = _turn(game_id)
    if turn is None or turn.playing is None or not _failed(turn):
        return None
    return turn.playing.exception()


async def next_scene(game_id: str, after: int, wait: float) -> Scene | None:
    """Wait up to ``wait`` seconds for a scene after ``after``; the newest scene
    then, or None if there is none yet."""
    until = asyncio.get_running_loop().time() + wait
    while True:
        scene = game.get_current_scene(game_id)
        if scene is not None and scene.id > after:
            return scene
        turn = _turn(game_id)
        if asyncio.get_running_loop().time() >= until or (turn and _failed(turn)):
            return None
        await asyncio.sleep(POLL_SECONDS)


def _kind(scene: Scene) -> str:
    return scene.prompt.type if scene.prompt else "action"


def _failed(turn: Turn) -> bool:
    task = turn.playing
    return bool(task and task.done() and task.exception() is not None)


def _play(game_id: str, turn: Turn, kind: str, targets: list[str]) -> None:
    action = party_action(kind, targets, turn.moves)

    async def play() -> Scene | None:
        async with _turn_locks.setdefault(game_id, asyncio.Lock()):
            with game_log.for_game(game_id):
                scene = await game.advance_scene(game_id, action)
        _drop_old_questions(game_id)
        return scene

    turn.playing = asyncio.create_task(play())


# How often waiting loops look again.
POLL_SECONDS = 0.2


# --- The game's AI player ---------------------------------------------------------
#
# An AI companion's move belongs to the game, not to a browser tab: a page or an
# agent asking for it gets the one under way, and its move goes into the turn
# when it's done.
_moves: dict[tuple[str, int, str], asyncio.Task[str | None]] = {}


async def ai_move(game_id: str, hero_name: str) -> str | None:
    """An AI companion's answer to the current prompt. It may first ask the game
    master or talk to the party; a person or an agent answers through
    answer_player."""
    task = start_ai_move(game_id, hero_name)
    return await asyncio.shield(task) if task else None


def start_ai_move(game_id: str, hero_name: str) -> asyncio.Task[str | None] | None:
    """Start an AI companion's move without waiting for it, or find the one
    already under way. A failed move is started again."""
    scene = game.get_current_scene(game_id)
    if scene is None:
        return None
    key = (game_id, scene.id, hero_name)
    task = _moves.get(key)
    if task is None or (task.done() and task.exception() is not None):
        task = asyncio.create_task(_ai_move(game_id, scene.id, hero_name))
        _moves[key] = task
    return task


def ai_move_failed(game_id: str, hero_name: str) -> bool:
    """Whether an AI companion's move on the current scene failed: its move is
    then the people's to type in."""
    scene = game.get_current_scene(game_id)
    task = _moves.get((game_id, scene.id, hero_name)) if scene else None
    return bool(
        task and task.done() and (task.exception() is not None or not task.result())
    )


async def _ai_move(game_id: str, scene_id: int, hero_name: str) -> str | None:
    with game_log.for_game(game_id):
        move = await game.ai_move(game_id, hero_name, _ask_player(game_id))
    if move:
        try:
            give_moves(game_id, scene_id, {hero_name: move})
        except (TurnTaken, ValueError) as e:
            logger.info(f"{hero_name}'s move came too late: {e}")
    return move


# --- At the table -------------------------------------------------------------------
#
# A word to a person's or an agent's hero waits here until they answer: a person
# on any open page, an agent at its seat. A person or an agent saying something
# doesn't wait for the answer (two agents waiting on each other would never
# answer); it shows at the table when it comes.
_waiting: dict[tuple[str, int, int], asyncio.Future[str]] = {}
_talks: set[asyncio.Task[str]] = set()


def _ask_player(game_id: str) -> game.AskPlayer:
    async def ask(speaker: str, hero: str, message: str) -> str:
        scene = game.get_current_scene(game_id)
        assert scene is not None
        key = (game_id, scene.id, len(scene.table_talk) - 1)
        _waiting[key] = asyncio.get_running_loop().create_future()
        seat = _seat_of(game_id, hero)
        if seat and played_by(game_id, hero) == "claude":
            summon_claude(game_id, seat)
        try:
            return await _waiting[key]
        finally:
            del _waiting[key]

    return ask


def _drop_old_questions(game_id: str) -> None:
    """Words still waiting for an answer when the scene moved on stay unanswered."""
    scene = game.get_current_scene(game_id)
    for key, waiting in list(_waiting.items()):
        if key[0] == game_id and scene is not None and key[1] != scene.id:
            waiting.cancel()


def waiting_questions(game_id: str) -> list[int]:
    """Table talk entries on the current scene waiting for an answer from a
    person or an agent."""
    scene = game.get_current_scene(game_id)
    if scene is None:
        return []
    return [
        i
        for i in range(len(scene.table_talk))
        if waiting_for_player(game_id, scene.id, i)
    ]


def waiting_for_player(game_id: str, scene_id: int, index: int) -> bool:
    """Whether table talk entry ``index`` waits for its hero's player to answer."""
    waiting = _waiting.get((game_id, scene_id, index))
    return waiting is not None and not waiting.done()


def answer_player(game_id: str, scene_id: int, index: int, answer: str) -> None:
    """The player of the hero spoken to answers table talk entry ``index``."""
    waiting = _waiting.get((game_id, scene_id, index))
    if waiting is not None and not waiting.done():
        waiting.set_result(answer.strip() or "(no answer)")


async def ask_game_master(game_id: str, hero_name: str, question: str) -> str:
    """A hero's question to the game master; uses one of the hero's questions."""
    with game_log.for_game(game_id):
        return await game.ask_game_master(game_id, hero_name, question)


async def say(game_id: str, speaker: str, to: str, message: str) -> str | None:
    """A hero says something to another. An AI companion answers at once, and
    the answer is returned; a person or an agent answers when they can (None)."""
    with game_log.for_game(game_id):
        if played_by(game_id, to) == "ai":
            return await game.talk(game_id, speaker, to, message)
        task = asyncio.create_task(
            game.talk(game_id, speaker, to, message, _ask_player(game_id))
        )
    _talks.add(task)
    task.add_done_callback(_talks.discard)
    await asyncio.sleep(0)  # let it record what was said
    if task.done():
        task.result()  # raise what went wrong, such as an unknown hero
    return None


# --- Agents' seats ------------------------------------------------------------------
#
# A hero played by an agent waits for one to sit in its seat (mcp_seat). One agent
# holds a seat at a time; one that hasn't been back for SEAT_LEASE seconds has
# left it, so another can sit down. The game master's chair is core/chair.py.
SEAT_LEASE = 300  # seconds
_seats: dict[tuple[str, str], tuple[str, float]] = {}


def take_seat(game_id: str, hero: str, holder: str) -> str:
    """``holder`` (an agent's MCP session) sits in an agent hero's seat; returns
    the hero's name. Raises ValueError when the hero isn't an agent's, or another
    agent holds the seat."""
    state = game.get_game_state(game_id)
    found = game.find_hero(state, hero) if state else None
    if found is None:
        raise ValueError(f"No hero called {hero!r}")
    if found.played_by != "agent":
        who = {
            "person": "a person",
            "ai": "the game's AI player",
            "claude": "Claude, summoned by the game",
        }[found.played_by]
        raise ValueError(f"{found.name} is played by {who}, not by an agent")
    other = seat_holder(game_id, found.name)
    if other not in (None, holder):
        raise ValueError(f"Another agent sits in {found.name}'s seat")
    _seats[(game_id, found.name)] = (holder, time.monotonic())
    return found.name


def leave_seat(game_id: str, hero: str, holder: str) -> None:
    if seat_holder(game_id, hero) == holder:
        del _seats[(game_id, hero)]


def seat_holder(game_id: str, hero: str) -> str | None:
    """Who sits in a hero's seat; None when it's free."""
    held = _seats.get((game_id, hero))
    if held is None or time.monotonic() - held[1] > SEAT_LEASE:
        return None
    return held[0]


def seated_heroes(game_id: str, holder: str) -> list[str]:
    """The heroes ``holder`` sits in, in party order; being asked counts as
    being back, so it keeps the seats."""
    claude = _claude_tokens.get(holder)
    if claude is not None:  # a run of Claude, in the one seat it was summoned to
        hero = _hero_at(game_id, claude[1]) if claude[0] == game_id else None
        return [hero] if hero else []
    state = game.get_game_state(game_id)
    heroes = [
        c.name
        for c in (state.characters if state else [])
        if seat_holder(game_id, c.name) == holder
    ]
    for name in heroes:
        _seats[(game_id, name)] = (holder, time.monotonic())
    return heroes


# --- Claude's heroes ------------------------------------------------------------------
#
# Nobody waits at the seat of a hero Claude plays (played_by "claude"): the game
# summons Claude when there is something for that hero's player to do (a hero to
# choose, a move the scene waits for, a word from another hero to answer). The
# run sits in the hero's seat by a secret header, does it with the seat's tools
# (mcp_seat), and stops; whatever is still the hero's then summons it again. One
# run per hero at a time. A run that leaves the hero's work as it was is a
# failed try; after CLAUDE_TRIES the page says so and can try again. The hero's
# conversation is saved with the game and resumed on every run, so Claude
# remembers the adventure; one Claude Code has deleted is started anew.

CLAUDE_TRIES = 3
SEAT_HEADER = "x-adventures-claude"
claude_role: claude_code.Role | None = None  # set by the app when it starts

_claude_tokens: dict[str, tuple[str, int]] = {}  # header -> (game, seat)
_claude_runs: dict[tuple[str, int], asyncio.Task[None]] = {}
_claude_failed: dict[tuple[str, int], tuple[tuple[str, ...], str]] = {}
_claude_conversations: dict[tuple[str, int], str] = {}  # before the hero exists


def summon_claude(game_id: str, seat: int) -> None:
    """Summon Claude for a seat it plays, when there is something to do there
    and no run is under way, unless it failed at just that."""
    key = (game_id, seat)
    running = _claude_runs.get(key)
    if claude_role is None or (running is not None and not running.done()):
        return
    if game_id in _closed:
        return
    work = _claude_work(game_id, seat)
    failed = _claude_failed.get(key)
    if work is None or (failed is not None and failed[0] == work):
        return
    _claude_runs[key] = asyncio.create_task(_claude_plays(game_id, seat))


def claude_failure(game_id: str, hero: str) -> str | None:
    """Why Claude couldn't do what its hero has to do now, if it couldn't."""
    seat = _seat_of(game_id, hero)
    return _claude_failure_at(game_id, seat) if seat else None


def retry_claude(game_id: str, hero: str) -> None:
    """Summon Claude again for a hero it couldn't play."""
    seat = _seat_of(game_id, hero)
    if seat:
        _claude_failed.pop((game_id, seat), None)
        summon_claude(game_id, seat)


def claude_playing(game_id: str, hero: str) -> bool:
    """Whether a run of Claude is playing this hero right now."""
    run = _claude_runs.get((game_id, _seat_of(game_id, hero) or 0))
    return run is not None and not run.done()


def _claude_failure_at(game_id: str, seat: int) -> str | None:
    failed = _claude_failed.get((game_id, seat))
    if failed is None or failed[0] != _claude_work(game_id, seat):
        return None
    return failed[1]


def _claude_work(game_id: str, seat: int) -> tuple[str, ...] | None:
    """What a seat Claude plays has to do now: choose its hero, answer words
    waiting for it, give its move; None when nothing."""
    state = game.get_game_state(game_id)
    if state is None or state.played_by_at(seat) != "claude":
        return None
    casting = _castings.get(game_id)
    if casting is not None:
        if casting.open and seat in casting.theirs and seat not in casting.choices:
            return ("choose",)
        return None
    hero = _hero_at(game_id, seat)
    scene = game.get_current_scene(game_id)
    if hero is None or scene is None or scene.game_status != "ongoing":
        return None
    work = tuple(
        f"answer {i}"
        for i in waiting_questions(game_id)
        if scene.table_talk[i].to == hero
    )
    if hero in _claude_moves(game_id, state, scene):
        work += (f"move {scene.id}",)
    return work or None


def _claude_moves(game_id: str, state: Game, scene: Scene) -> list[str]:
    """The heroes whose move the turn waits for from Claude: its heroes the
    prompt is for, or on a party choice without people or agents, its first."""
    missing = missing_moves(game_id)
    if _kind(scene) != "party_choice":
        return missing
    if not missing or any(c.played_by in ("person", "agent") for c in state.characters):
        return []
    return [c.name for c in state.characters if c.played_by == "claude"][:1]


async def _claude_plays(game_id: str, seat: int) -> None:
    """Summon Claude until the seat has nothing to do, or it fails at it."""
    tries, said = 0, ""
    while (work := _claude_work(game_id, seat)) is not None:
        if tries == CLAUDE_TRIES:
            _claude_failed[(game_id, seat)] = (work, said or "Claude didn't do it.")
            return
        try:
            said = await _claude_run(game_id, seat, work)
        except RuntimeError as e:
            said = str(e)
            logger.warning(f"Claude, at seat {seat} of game {game_id}: {said}")
        tries = tries + 1 if _claude_work(game_id, seat) == work else 0


async def _claude_run(game_id: str, seat: int, work: tuple[str, ...]) -> str:
    assert claude_role is not None
    state = _state(game_id)
    hero = _hero_at(game_id, seat)
    character = game.find_hero(state, hero) if hero else None
    conversation = (character.conversation if character else None) or (
        _claude_conversations.get((game_id, seat))
    )
    resume = conversation is not None
    if conversation is None:
        conversation = str(uuid.uuid4())
        _remember_conversation(game_id, seat, conversation)
    header = {SEAT_HEADER: _claude_token(game_id, seat)}
    prompt = _claude_prompt(game_id, hero, work)
    with game_log.for_game(game_id):
        try:
            return await claude_code.run(
                claude_role, prompt, conversation, resume, header
            )
        except claude_code.ConversationGone:
            _remember_conversation(game_id, seat, None)  # the next run starts anew
            raise


def _claude_prompt(game_id: str, hero: str | None, work: tuple[str, ...]) -> str:
    table = f"a Generated Adventures table (game {game_id})"
    if hero is None:
        return (
            f"You're a player at {table}, and one hero's seat there is yours. Look "
            "at the table (look), then choose your hero from the archetypes left "
            "(choose_hero). Then stop: the game master writes your hero, and the "
            "game calls you back when the adventure needs you."
        )
    now = []
    if any(w.startswith("move") for w in work):
        now.append(f"the scene waits for {hero}'s move")
    if any(w.startswith("answer") for w in work):
        now.append("another hero said something to you and waits for your answer")
    return (
        f"You play {hero} at {table}, from {hero}'s seat. Now "
        f"{' and '.join(now)}. Look at the table first (look). Answer what you're "
        "asked (answer), and take your turn if the scene waits for your move "
        f"(take_turn). Before you act you may ask the game master about what {hero} "
        "can see (ask_game_master), or talk a plan over with another hero "
        "(talk_to), then look with wait_seconds for the answer. Play in "
        f"character, from what {hero} has seen. Then stop: the game calls you "
        "back when it needs you again."
    )


def _remember_conversation(game_id: str, seat: int, conversation: str | None) -> None:
    """Keep the conversation of a seat Claude plays: with its hero, saved, or
    until its hero is written."""
    state = _state(game_id)
    hero = _hero_at(game_id, seat)
    character = game.find_hero(state, hero) if hero else None
    if character is not None:
        character.conversation = conversation
        persistence.save_game(state)
    elif conversation is not None:
        _claude_conversations[(game_id, seat)] = conversation
    else:
        _claude_conversations.pop((game_id, seat), None)


def _claude_token(game_id: str, seat: int) -> str:
    """The secret header a run of Claude for this seat sits in it by."""
    for token, at in _claude_tokens.items():
        if at == (game_id, seat):
            return token
    token = secrets.token_urlsafe(24)
    _claude_tokens[token] = (game_id, seat)
    return token


def _hero_at(game_id: str, seat: int) -> str | None:
    """The hero of a seat, once written."""
    casting = _castings.get(game_id)
    if casting is not None:
        return casting.heroes.get(seat)
    state = game.get_game_state(game_id)
    if state is None or len(state.characters) < seat:
        return None
    return state.characters[seat - 1].name


def _seat_of(game_id: str, hero: str) -> int | None:
    """The seat of a hero."""
    casting = _castings.get(game_id)
    if casting is not None:
        return next(
            (s for s, n in casting.heroes.items() if names_match(n, hero)), None
        )
    state = game.get_game_state(game_id)
    for seat, c in enumerate(state.characters if state else [], start=1):
        if names_match(c.name, hero):
            return seat
    return None


# --- Open and closed games -----------------------------------------------------------
#
# A game plays while a page has it open. When the last page on it has been gone
# for CLOSE_AFTER seconds (a reload comes back sooner), it closes: Claude's hero
# runs stop, and nothing summons Claude for it, hero or game master (a game
# master's run already writing finishes its job). Outside agents are told the
# table is closed. A page opening it again opens it: whatever waits summons
# Claude again. A game no page has opened since the app started is open.

CLOSE_AFTER = 60  # seconds
TABLE_CLOSED = (
    "The table is closed: nobody has the game open in the web app. Stop for "
    "now; the game goes on when someone opens it again."
)
_pages: dict[str, str] = {}  # page -> the game it shows
_gone: set[str] = set()  # pages disconnected, which may come back
_closing: dict[str, asyncio.TimerHandle] = {}
_closed: set[str] = set()


def page_shows(game_id: str, page: str) -> bool:
    """A page shows ``game_id``. Returns True for a page new here, whose
    leaving the caller then reports (page_left, page_back)."""
    before = _pages.get(page)
    _pages[page] = game_id
    _gone.discard(page)
    if before is not None and before != game_id:
        _close_later(before)
    _keep_open(game_id)
    return before is None


def page_left(page: str) -> None:
    """A page disconnected; it may come back."""
    _gone.add(page)
    if page in _pages:
        _close_later(_pages[page])


def page_back(page: str) -> None:
    """A disconnected page came back."""
    if page in _pages:
        _gone.discard(page)
        _keep_open(_pages[page])


def table_closed(game_id: str) -> bool:
    """Whether nobody has the game open."""
    return game_id in _closed


def _watched(game_id: str) -> bool:
    return any(g == game_id and p not in _gone for p, g in _pages.items())


def _keep_open(game_id: str) -> None:
    timer = _closing.pop(game_id, None)
    if timer is not None:
        timer.cancel()
    if game_id in _closed:
        _closed.discard(game_id)
        chair.GAME_MASTER.open(game_id)
        state = game.get_game_state(game_id)
        for seat in range(1, (state.heroes if state else 0) + 1):
            summon_claude(game_id, seat)
        logger.info(f"Game {game_id} is open again")


def _close_later(game_id: str) -> None:
    if _watched(game_id) or game_id in _closing or game_id in _closed:
        return
    loop = asyncio.get_running_loop()
    _closing[game_id] = loop.call_later(CLOSE_AFTER, _close, game_id)


def _close(game_id: str) -> None:
    _closing.pop(game_id, None)
    if _watched(game_id):
        return
    _closed.add(game_id)
    chair.GAME_MASTER.close(game_id)
    for (g, _seat), run in _claude_runs.items():
        if g == game_id:
            run.cancel()
    logger.info(f"Game {game_id} is closed: nobody has it open")


# --- Story graph (debug viewer) and story map -----------------------------------------


def get_story_graph(game_id: str) -> tuple[WorldGraph, int] | None:
    """A game's knowledge graph and its scene count, loading the save if needed."""
    game_state = game.load_game(game_id)
    if game_state is None:
        return None
    return game_state.world_graph, len(game_state.scenes)


def get_turn_log(game_id: str, scene_id: int) -> list[LogLine]:
    """What one scene did to a game's story graph, for the viewer's turn log."""
    game_state = game.load_game(game_id)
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
    game_state = game.load_game(game_id)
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
    """The game in memory, or loaded from its save if no one has it open."""
    return game.load_game(game_id)


def party_view(game_id: str) -> tuple[str, list[str]] | None:
    """What every player may see beside the scene: the story map as text (only
    what the party has found) and the party's character sheets."""
    state = game.get_game_state(game_id)
    if state is None or not state.scenes:
        return None
    story_map = party_map_text(state.world_graph, state.scenes[-1].id)
    return story_map, character_sheets(game_id)


def character_sheets(game_id: str) -> list[str]:
    """The party's character sheets, as every player may read them."""
    state = game.get_game_state(game_id)
    return [players.character_sheet(c) for c in (state.characters if state else [])]


def public_setting(game_id: str) -> str:
    """The scenario's setting, which every player may read; never the plot."""
    return game.public_setting(game_id)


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


def game_master_note(game_id: str | None) -> str | None:
    """What the page says while an agent game master works, or None."""
    state = game.get_game_state(game_id) if game_id else None
    if state is None or state.game_master == "built-in":
        return None
    if state.game_master == "claude":
        return "🪑 Claude is the game master: the game has summoned it to write this."
    return (
        "🪑 The game master is an outside agent: the game waits for one at the "
        "game master's chair (/gm/mcp)."
    )


# --- Failures ---------------------------------------------------------------------


def failure_hint(error: BaseException) -> str | None:
    """What a known text-model failure means for the players; None for anything else,
    which is a bug in the game."""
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
