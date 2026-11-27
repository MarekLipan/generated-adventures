"""
Core game state management.
This module is UI-agnostic.

It manages an in-memory mapping of games and exposes helpers to advance the
scene-based story by calling the generation steps.
"""

import logging
import random
from collections.abc import Awaitable, Callable
from datetime import datetime

from pydantic_ai import ModelRetry, RunContext, Tool
from pydantic_ai.tools import ToolDefinition

from . import chair, game_log, persistence
from .generation import gm, players, scenarios, scenes
from .generation.actions import read_action
from .knowledge import dice, turns
from .knowledge.actions import ActionCheck, action_catalog, check_action
from .knowledge.context import world_state
from .knowledge.plot import start_game_graph
from .knowledge.view import party_map_text
from .llm import GenerationError
from .models import (
    GAME_MASTER,
    Asset,
    Character,
    Game,
    GameMasterBy,
    GeneratedArchetype,
    PromptType,
    ScenarioTemplate,
    Scene,
    TableTalk,
)
from .names import names_match
from .prompts import (
    build_player_tools_note,
    hero_look,
    scene_story_context,
    setting_only,
)

logger = logging.getLogger(__name__)

# In-memory storage for active games, mapping game_id to a Game object.
games: dict[str, Game] = {}

# Scene ids count from 1; scene 0 in the story graph means "from the scenario".
OPENING_SCENE_ID = 1


def create_new_game(
    players: int,
    ai_companions: int = 0,
    agent_heroes: int = 0,
    game_master: GameMasterBy = "built-in",
    claude_heroes: int = 0,
) -> str:
    """Initializes a new game object and returns its ID."""
    new_game = Game(
        players=players,
        ai_companions=ai_companions,
        claude_heroes=claude_heroes,
        agent_heroes=agent_heroes,
        game_master=game_master,
    )
    _open(new_game)
    persistence.save_game(new_game)
    return new_game.id


def load_game(game_id: str) -> Game | None:
    """The game in memory, or else loaded from disk; None if there is none.

    A game already open is never read again from its save: agents, other pages
    and a turn being played all hold the one in memory, which is the newest.
    """
    if game_id in games:
        return games[game_id]
    game = persistence.load_game(game_id)
    if game:
        _open(game)
    return game


def _open(game: Game) -> None:
    games[game.id] = game
    if game.game_master != "built-in":
        chair.GAME_MASTER.games.add(game.id)
    if game.game_master == "claude":
        chair.GAME_MASTER.summoned.add(game.id)


def select_scenario_for_game(game_id: str, scenario_id: str):
    """Updates the game state with the selected scenario template.

    Args:
        game_id: ID of the game
        scenario_id: ID of the ScenarioTemplate to use
    """
    if game_id in games:
        # Load the scenario template to update its play count
        scenario = persistence.load_scenario_template(scenario_id)
        if scenario:
            scenario.times_played += 1
            scenario.last_played_at = datetime.now()
            persistence.save_scenario_template(scenario)

        games[game_id].scenario_id = scenario_id
        persistence.save_game(games[game_id])


def set_art_style(game_id: str, art_style: str):
    """Set the visual art style for all generated imagery in this game."""
    if game_id in games:
        games[game_id].art_style = art_style
        persistence.save_game(games[game_id])


def add_character_to_game(game_id: str, character: Character):
    """Adds a new character to the game state."""
    if game_id in games:
        games[game_id].characters.append(character)
        persistence.save_game(games[game_id])


def convert_party_characters_to_assets(game_id: str):
    """Converts all party characters into assets for visual consistency.

    This ensures that player characters are treated as assets with reference images
    in scene generation, maintaining visual consistency throughout the adventure.
    Should be called once after the party is finalized and before the first scene.
    """
    game = games.get(game_id)
    if not game:
        return

    for character in game.characters:
        # Create an asset for each player character if not already present
        # Use a deterministic ID based on character name to avoid duplicates
        asset_id = f"player_{character.name.lower().replace(' ', '_')}"

        if asset_id not in game.assets:
            asset = Asset(
                id=asset_id,
                name=character.name,
                type="npc",
                description=hero_look(character.appearance, character.age),
                image_path=character.image_path,
            )
            game.assets[asset_id] = asset

    persistence.save_game(game)


async def generate_opening_scene(game_id: str):
    """Generates the opening scene for the adventure.

    This should be called after the party has been selected and characters
    have been generated. It will create the first scene and update character
    states if needed.
    """
    game = games.get(game_id)
    if not game or not game.scenario_id or not game.characters:
        return

    # Load scenario template to get details
    scenario = persistence.load_scenario_template(game.scenario_id)
    if not scenario:
        return

    # Convert party characters to assets for visual consistency
    convert_party_characters_to_assets(game_id)

    # This game's story graph: a fresh copy of the scenario's plot with the real heroes.
    if game.world_graph.is_empty():
        game.world_graph = start_game_graph(
            scenario.plot_graph,
            [c.name for c in game.characters],
            opening_scene=OPENING_SCENE_ID,
        )

    # Generate initial locations for the adventure if not already done
    if not game.locations:
        game.locations = await scenarios.generate_initial_locations(
            scenario.name,
            scenario.dm_notes,
            graph=game.world_graph,
        )

    # The plot as it stands before the opening scene.
    state = world_state(game.world_graph, OPENING_SCENE_ID - 1)

    # Generate the very first scene for the players (and get updated character states, assets, and locations)
    (
        opening_scene,
        updated_characters,
        updated_assets,
        updated_locations,
    ) = await scenes.generate_opening_scene(
        game_id,
        scenario.name,
        scene_story_context(scenario.dm_notes, state),
        game.characters,
        game.assets,
        game.locations,
        scene_id=OPENING_SCENE_ID,
        art_style=game.art_style,
        scale=scenario.scale or "any",
        review=_review(game, OPENING_SCENE_ID),
    )
    opening_scene.world_state = state or None
    _apply_turn(game, opening_scene)
    game.scenes.append(opening_scene)
    game.characters = updated_characters  # Update character states
    game.assets = updated_assets  # Update assets
    game.locations = updated_locations  # Update locations

    persistence.save_game(game)


def get_game_state(game_id: str) -> Game | None:
    """Retrieves the current state of a game as a Pydantic object."""
    return games.get(game_id)


def get_scenario_from_game(game_id: str) -> ScenarioTemplate | None:
    """Retrieves the scenario template for a game."""
    game = get_game_state(game_id)
    if not game or not game.scenario_id:
        return None
    return persistence.load_scenario_template(game.scenario_id)


def get_current_scene(game_id: str) -> Scene | None:
    """Return the last scene in the game's scene list, if any."""
    game_state = get_game_state(game_id)
    if not game_state or not game_state.scenes:
        return None
    return game_state.scenes[-1]


async def advance_scene(game_id: str, player_action: str | None) -> Scene | None:
    """Generate and append the next scene based on a player's action.

    Returns the newly-created Scene, or None when the game or its scenario is
    missing. If generation fails, the game is left exactly as it was, so the
    player can send the same action again.
    """
    game_state = get_game_state(game_id)
    if not game_state:
        return None

    last_scene = get_current_scene(game_id)
    last_id = last_scene.id if last_scene else 0

    # The action counts as taken only once its scene exists.
    actions = list(game_state.player_actions)
    if player_action is not None:
        actions.append(player_action)
        game_log.record(
            f"Player action after scene {last_id}", {"action": player_action}, game_id
        )

    # Build complete conversation history with scenes, prompts, and player actions
    # This gives the AI full context of the entire exchange
    conversation_history = []
    for i, scene in enumerate(game_state.scenes):
        conversation_history.append(
            {
                "scene_id": scene.id,
                "scene_text": scene.text,
                "prompt": scene.prompt,
                "shot": scene.shot,
                "summary": scene.summary,
                "player_action": actions[i] if i < len(actions) else None,
            }
        )

    # Get scenario details from template
    scenario = get_scenario_from_game(game_id)
    if not scenario:
        return None

    # The story graph as it stands after the last scene, and what the action
    # takes for granted that it rules out.
    state = world_state(game_state.world_graph, last_id)
    action_check = await _check_action(game_state, last_id, player_action)
    gm_tools, gm_rolls = _gm_dice(game_state, last_id)

    (
        next_scene,
        updated_characters,
        updated_assets,
        updated_locations,
    ) = await scenes.generate_next_scene(
        game_id=game_id,
        scenario_name=scenario.name,
        scenario_details=scene_story_context(scenario.dm_notes, state),
        characters=game_state.characters,
        last_scene_id=last_id,
        player_action=player_action,
        conversation_history=conversation_history,
        existing_assets=game_state.assets,
        existing_locations=game_state.locations,
        art_style=game_state.art_style,
        scale=scenario.scale or "any",
        review=_review(game_state, last_id + 1),
        action_notes=[n.text for n in action_check.notes] if action_check else [],
        gm_tools=gm_tools,
        table_talk=last_scene.table_talk if last_scene else [],
    )
    game_state.player_actions = actions
    next_scene.world_state = state or None
    next_scene.gm_rolls = gm_rolls
    next_scene.action_check = action_check
    _apply_turn(game_state, next_scene)
    game_state.scenes.append(next_scene)
    game_state.characters = updated_characters  # Update character states
    game_state.assets = updated_assets  # Update assets
    game_state.locations = updated_locations  # Update locations
    _refill_questions(game_state, next_scene.id)
    persistence.save_game(game_state)
    return next_scene


# --- The story graph, turn by turn -------------------------------------------------


async def _check_action(
    game: Game, scene: int, action: str | None
) -> ActionCheck | None:
    """What the action takes for granted, checked against the graph after ``scene``.

    Without a usable reading the scene is still written, just without notes.
    """
    graph = game.world_graph
    if not action or graph.is_empty():
        return None
    try:
        reading = await read_action(action, action_catalog(graph, scene))
    except GenerationError as e:
        logger.warning(f"Couldn't read the action after scene {scene}: {e}")
        return None
    carried = [item.name for hero in game.characters for item in hero.inventory]
    check = ActionCheck(
        claims=reading.claims, notes=check_action(graph, scene, reading, carried)
    )
    game_log.record(
        f"Action check after scene {scene}",
        {
            "takes for granted": [
                f"{c.kind}: {c.name or '-'} ({c.quote})" for c in check.claims
            ]
            or "nothing",
            "notes for the game master": [n.text for n in check.notes] or "none",
        },
        game.id,
    )
    return check


def _gm_dice(game: Game, scene: int) -> tuple[list[Callable], list[str]]:
    """The game master's dice for the next scene, and the list they record into.

    The model decides when to roll; ``core.knowledge.dice`` decides what the roll
    means, from the story graph as it stood after ``scene``.
    """
    rolls: list[str] = []

    def hidden_check(what: str, difficulty: dice.Difficulty) -> str:
        """Roll for something uncertain that no hero rolls for, such as whether the
        guard notices the party. Returns success or failure: play it as it falls."""
        rolls.append(dice.check(what, random.randint(1, 10), difficulty))
        return rolls[-1]

    def reaction_roll(character: str) -> str:
        """Roll how a character reacts to the party when it isn't certain: a first
        meeting, a request for help, persuasion, a bribe, a threat. Counts their
        attitude toward the party. Returns the reaction to play."""
        two_d6 = (random.randint(1, 6), random.randint(1, 6))
        rolls.append(dice.reaction(game.world_graph, scene, character, two_d6))
        return rolls[-1]

    return [hidden_check, reaction_roll], rolls


def _review(game: Game, scene_id: int):
    """Checks a scene's report against the graph before the scene is rendered."""
    return lambda report: (
        turns.check_turn(game.world_graph, scene_id, report).violations
    )


def _apply_turn(game: Game, scene: Scene) -> None:
    """Apply what the scene validly changed to the graph, and log every decision.

    A victory the plot doesn't allow yet falls back to "ongoing".
    """
    if scene.report is None:
        return
    check = turns.check_turn(game.world_graph, scene.id, scene.report)
    turns.apply_turn(game.world_graph, scene.id, check)
    check.log.retried_for = scene.graph_log.retried_for if scene.graph_log else []
    scene.graph_log = check.log
    if check.log.ending_blocked:
        scene.game_status = "ongoing"
    game_log.record(
        f"Story graph after scene {scene.id}",
        {
            "asked again for": check.log.retried_for or "nothing",
            "accepted": [e.change for e in check.log.entries if e.accepted]
            or "nothing",
            "rejected": [
                f"{e.change}: {e.reason}" for e in check.log.entries if not e.accepted
            ]
            or "nothing",
        },
        game.id,
    )


# --- AI companions and table talk ----------------------------------------------------

# The game master answers a hero's questions from a bank that refills slowly, so
# asking is a decision: a hero starts with Character.gm_questions (2), gets one
# more every QUESTIONS_REFILL_EVERY scenes, and holds QUESTIONS_CAP at most.
QUESTIONS_REFILL_EVERY = 3
QUESTIONS_CAP = 3
# Words an AI companion may say to the party in one move.
TALKS_PER_MOVE = 2

# Asks whoever plays a hero outside the game (a person, or an agent at the
# hero's seat) for its answer: (speaker, hero spoken to, message) -> reply.
AskPlayer = Callable[[str, str, str], Awaitable[str]]


def ai_hero(game: Game, name: str) -> Character | None:
    """The hero the game's AI player plays that a name refers to, if any."""
    hero = find_hero(game, name)
    return hero if hero and hero.played_by == "ai" else None


def find_hero(game: Game, name: str) -> Character | None:
    return next((c for c in game.characters if names_match(c.name, name)), None)


async def ai_move(
    game_id: str, hero_name: str, ask_player: AskPlayer | None = None
) -> str | None:
    """An AI companion's answer to the current prompt, as a player would enter it.

    The agent gets only what the players have, never the plot. Before answering it
    may ask the game master (from its bank) or talk to another hero: an AI
    companion answers at once, anyone else through ``ask_player``. Without
    ``ask_player`` it can only talk to AI companions.
    """
    game = get_game_state(game_id)
    scene = get_current_scene(game_id)
    hero = ai_hero(game, hero_name) if game else None
    if game is None or scene is None or hero is None:
        return None
    others = [
        c.name
        for c in game.characters
        if c is not hero and (c.played_by == "ai" or ask_player is not None)
    ]
    return await players.decide_move(
        _seat(game, hero),
        scene.prompt or PromptType(type="action", prompt_text="What now?"),
        tools=_companion_tools(game, hero, others, ask_player),
        tools_note=build_player_tools_note(
            hero.name, hero.gm_questions, QUESTIONS_REFILL_EVERY, QUESTIONS_CAP, others
        ),
    )


def public_setting(game_id: str) -> str:
    """The scenario's setting, which every player may read; never the plot."""
    scenario = get_scenario_from_game(game_id)
    return setting_only(scenario.dm_notes) if scenario else ""


async def ai_choose_hero(
    game_id: str, archetypes: list[GeneratedArchetype]
) -> tuple[GeneratedArchetype, players.HeroChoice]:
    """The hero the game's AI player chooses to play, from ``archetypes``."""
    game = get_game_state(game_id)
    party = game.characters if game else []
    return await players.choose_hero(public_setting(game_id), party, archetypes)


async def ask_game_master(game_id: str, hero_name: str, question: str) -> str:
    """A hero's question to the game master, answered from what the hero could
    know, recorded as canon. Raises ValueError when the hero has none left."""
    game = get_game_state(game_id)
    hero = find_hero(game, hero_name) if game else None
    if game is None or hero is None:
        raise ValueError(f"No hero called {hero_name!r}")
    return await _ask_game_master(game, hero, question)


async def talk(
    game_id: str,
    speaker: str,
    listener: str,
    message: str,
    ask_player: AskPlayer | None = None,
) -> str:
    """One hero speaks to another, who answers once: an AI companion at once,
    anyone else through ``ask_player``."""
    game = get_game_state(game_id)
    hero = find_hero(game, listener) if game else None
    if game is None or hero is None:
        raise ValueError(f"No hero called {listener!r}")
    if names_match(hero.name, speaker):
        raise ValueError("A hero can't talk to themselves")
    return await _talk(game, speaker, hero, message, ask_player)


def _seat(game: Game, hero: Character) -> players.Seat:
    return players.Seat(
        hero=hero,
        party=game.characters,
        scenes=game.scenes,
        actions=game.player_actions,
        setting=public_setting(game.id),
        story_map=party_map_text(game.world_graph, game.scenes[-1].id),
    )


def _companion_tools(
    game: Game, hero: Character, others: list[str], ask_player: AskPlayer | None
) -> list[Tool]:
    """The tools an AI companion may use before its move. Code keeps the limits:
    a tool disappears once its budget is spent."""
    talks = [0]

    async def ask_game_master(question: str) -> str:
        """Ask the game master about something your hero could see, hear or know
        right now. Uses one of your questions."""
        return await _ask_game_master(game, hero, question)

    async def talk_to(hero_name: str, message: str) -> str:
        """Say something to another hero in the party; returns what they answer."""
        listener = find_hero(game, hero_name)
        if listener is None or listener.name not in others:
            raise ModelRetry(f"You can talk to: {', '.join(others)}.")
        talks[0] += 1
        return await _talk(game, hero.name, listener, message, ask_player)

    async def has_questions(ctx: RunContext, tool: ToolDefinition):
        return tool if hero.gm_questions > 0 else None

    async def may_talk(ctx: RunContext, tool: ToolDefinition):
        return tool if others and talks[0] < TALKS_PER_MOVE else None

    return [
        Tool(ask_game_master, prepare=has_questions),
        Tool(talk_to, prepare=may_talk),
    ]


async def _ask_game_master(game: Game, hero: Character, question: str) -> str:
    if hero.gm_questions <= 0:
        raise ValueError(f"{hero.name} has no questions left for the game master")
    scene = game.scenes[-1]
    answer = await gm.answer_question(
        hero.name,
        question,
        scene.text,
        world_state(game.world_graph, scene.id),
        scene.table_talk,
    )
    hero.gm_questions -= 1  # only an answered question is spent
    entry = _record(
        game, TableTalk(speaker=hero.name, to=GAME_MASTER, message=question)
    )
    entry.reply = answer
    persistence.save_game(game)
    return answer


async def _talk(
    game: Game,
    speaker: str,
    listener: Character,
    message: str,
    ask_player: AskPlayer | None,
) -> str:
    """One word to a hero and its answer: an AI companion's at once, a person's
    or an agent's when they give it."""
    if listener.played_by != "ai" and ask_player is None:
        raise ValueError(f"No way to ask {listener.name}'s player")
    entry = _record(game, TableTalk(speaker=speaker, to=listener.name, message=message))
    if listener.played_by == "ai":
        answer = await players.reply(_seat(game, listener), speaker, message)
    else:
        assert ask_player is not None
        answer = await ask_player(speaker, listener.name, message)
    entry.reply = answer
    persistence.save_game(game)
    return answer


def _record(game: Game, entry: TableTalk) -> TableTalk:
    game.scenes[-1].table_talk.append(entry)
    game_log.record(
        f"At the table: {entry.speaker} to {entry.to}", {"message": entry.message}
    )
    return entry


def _refill_questions(game: Game, scene_id: int) -> None:
    if scene_id % QUESTIONS_REFILL_EVERY == 0:
        for hero in game.characters:
            hero.gm_questions = min(QUESTIONS_CAP, hero.gm_questions + 1)
