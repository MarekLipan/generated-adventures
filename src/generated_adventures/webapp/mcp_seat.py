"""A seat at the table: play a person's hero from any MCP client, such as Claude.

The seat sees what a player at the table sees, and nothing more: the scene, the
game master's prompt, what was said at the table, the party's story map (only
what the party has found) and the party's character sheets. It has no tool for
the story graph or the plot, so the information boundary is the tool list
itself. Its actions go through the same engine as the browser's: questions to
the game master come from the hero's bank, AI companions make their own moves,
and a dice check is rolled by the game, because a model can't roll fairly.

It runs inside the web app (MCP over HTTP at /seat/mcp), so it shares live games
with the browser: a turn played in one shows up in the other, and a turn can
only be played once. Every tool is async, so it runs on the app's event loop:
the tools start AI companions' moves and answer the questions those moves wait
on. Text only: it never returns pictures, which are made from player photos.
"""

import asyncio
import random

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from generated_adventures.core.models import Game
from generated_adventures.mcp_refusals import refusals
from generated_adventures.webapp.services import game_flow

DIE_SIDES = {"d6": 6, "d10": 10}
# How often take_turn checks on AI companions still deciding.
POLL_SECONDS = 0.5

seat = MCPServer(
    name="adventures-seat",
    title="Generated Adventures: a seat at the table",
    instructions=(
        "You play a person's hero in a tabletop adventure run by an AI game "
        "master. Start with list_tables, then look at a game. Before acting you "
        "may ask the game master about what your hero can see (questions are "
        "scarce) or talk to an AI companion. Then take_turn. Play in character, "
        "for your own heroes only; the game master decides what happens."
    ),
)
LOOKS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ACTS = ToolAnnotations(read_only_hint=False, open_world_hint=False)


@seat.tool(annotations=LOOKS)
@refusals
async def list_tables() -> str:
    """Games under way: id, scenario, scene and party. AI companions play their
    own heroes; you play the others."""
    lines = []
    for game_id, scenario, summary in game_flow.list_saved_games():
        state = game_flow.open_game(game_id)
        if state is None or not state.scenes:
            continue
        status = state.scenes[-1].game_status
        party = ", ".join(
            c.name + (" (AI companion)" if c.played_by == "ai" else "")
            for c in state.characters
        )
        lines.append(
            f"- {game_id}: {scenario}, scene {state.scenes[-1].id} ({status}); "
            f"{summary}; party: {party}"
        )
    return "\n".join(lines) or "No games under way. Start one in the web app."


@seat.tool(annotations=LOOKS)
@refusals
async def look(game_id: str) -> str:
    """The table as your heroes see it: the scene, what the game master asks and
    of whom, what was said at the table, questions waiting for your answer, your
    questions left for the game master, the story map and the party's sheets.
    Looking also lets AI companions start on their moves."""
    state = _game(game_id)
    scene = state.scenes[-1]
    parts = [f"# Scene {scene.id}", scene.text]
    if scene.game_status != "ongoing":
        parts.append(f"The adventure has ended: {scene.game_status}.")
        return "\n\n".join(parts)

    targets = game_flow.prompt_targets(game_id)
    prompt = scene.prompt
    kind = prompt.type if prompt else "action"
    ai = set(game_flow.ai_heroes(game_id, targets)) if kind != "party_choice" else set()
    lines = [
        f"## The game master asks {', '.join(targets)} ({kind}): "
        f"{prompt.prompt_text if prompt else 'What do you do?'}"
    ]
    if kind == "dice_check":
        lines.append("The game rolls the dice for everyone when you take the turn.")
    elif kind == "party_choice" and prompt and prompt.options:
        lines.append("The party chooses one of:")
        lines += [f"- {option}" for option in prompt.options]
    for name in targets:
        if name in ai:
            game_flow.start_ai_move(game_id, name)
            move = game_flow.ai_move_status(game_id, name)
            lines.append(
                f"- {name} (AI companion): "
                + (f"decided: {move}" if move else "still deciding")
            )
        elif kind not in ("dice_check", "party_choice"):
            lines.append(f"- {name}: your move")
    parts.append("\n".join(lines))

    if scene.table_talk:
        talk = game_flow.format_table_talk(scene.table_talk)
        waiting = [
            f"- [{i}] {scene.table_talk[i].speaker} asks {scene.table_talk[i].to}: "
            f"{scene.table_talk[i].message} (answer with answer_companion)"
            for i in game_flow.waiting_questions(game_id)
        ]
        parts.append("## Said at the table\n" + talk)
        if waiting:
            parts.append("## Waiting for your answer\n" + "\n".join(waiting))

    people = [c for c in state.characters if c.played_by == "person"]
    parts.append(
        "## Your questions for the game master\n"
        + "\n".join(f"- {c.name}: {c.gm_questions} left" for c in people)
    )
    view = game_flow.party_view(game_id)
    if view:
        story_map, sheets = view
        parts += ["## Story map", story_map, "## The party", "\n\n".join(sheets)]
    return "\n\n".join(parts)


@seat.tool(annotations=ACTS)
@refusals
async def ask_game_master(game_id: str, hero: str, question: str) -> str:
    """Ask the game master about something your hero could see, hear or know
    right now, before you act. Uses one of the hero's scarce questions; the
    answer becomes part of the story."""
    _person(_game(game_id), hero)
    return await game_flow.ask_game_master(game_id, hero, question)


@seat.tool(annotations=ACTS)
@refusals
async def talk_to_companion(
    game_id: str, hero: str, companion: str, message: str
) -> str:
    """Say something to an AI companion, in character, to plan together. It
    answers once."""
    _person(_game(game_id), hero)
    return await game_flow.talk_to_companion(game_id, hero, companion, message)


@seat.tool(annotations=ACTS)
@refusals
async def answer_companion(game_id: str, question: int, answer: str) -> str:
    """Answer what an AI companion asked your hero: `question` is its number in
    look's "Waiting for your answer"."""
    state = _game(game_id)
    scene = state.scenes[-1]
    if question not in game_flow.waiting_questions(game_id):
        raise ValueError(f"Nothing waits for an answer at [{question}]; look again")
    entry = scene.table_talk[question]
    _person(state, entry.to)
    game_flow.answer_person(game_id, scene.id, question, answer)
    return f"{entry.to} answered {entry.speaker}."


@seat.tool(annotations=ACTS)
@refusals
async def take_turn(
    game_id: str,
    scene: int,
    moves: dict[str, str] | None = None,
    choice: str | None = None,
) -> str:
    """Answer the game master's prompt for `scene`, the number look shows.

    moves: what each of your heroes the prompt is for does or says, by name,
    e.g. {"Mira Quill": "I ask Joss who lit the lantern."}; one or two
    sentences, first person, in character. Leave them out on a dice check: the
    game rolls. choice: on a party choice, one of the options word for word.
    AI companions move by themselves. Returns the next scene, as look would."""
    state = _game(game_id)
    current = state.scenes[-1]
    if current.id != scene:
        raise ValueError(f"The story is at scene {current.id}, not {scene}; look again")
    prompt = current.prompt
    kind = prompt.type if prompt else "action"
    targets = game_flow.prompt_targets(game_id)

    if kind == "party_choice" and prompt and prompt.options:
        picked = next(
            (o for o in prompt.options if choice and o.casefold() == choice.casefold()),
            None,
        )
        if picked is None:
            raise ValueError("Choose one of: " + "; ".join(prompt.options))
        chosen = {targets[0]: picked}
    elif kind == "dice_check":
        sides = DIE_SIDES[(prompt.dice_type if prompt else None) or "d10"]
        chosen = {name: str(random.randint(1, sides)) for name in targets}
    else:
        chosen = await _gather_moves(game_id, targets, moves or {})
        if isinstance(chosen, str):
            return chosen  # someone is still waiting on you

    action = game_flow.party_action(kind, targets, chosen)
    try:
        await game_flow.advance_scene(game_id, action, answering=scene)
    except game_flow.TurnTaken as e:
        raise ValueError(f"{e} Look again.") from e
    return await look(game_id)


async def _gather_moves(
    game_id: str, targets: list[str], moves: dict[str, str]
) -> dict[str, str] | str:
    """Every target's move: yours from ``moves``, the AI companions' as they
    decide. Returns a message instead when a companion waits for your answer."""
    ai = set(game_flow.ai_heroes(game_id, targets))
    chosen: dict[str, str] = {}
    missing = []
    for name in targets:
        if name in ai:
            continue
        given = next((m for k, m in moves.items() if _same_hero(k, name)), None)
        if given and given.strip():
            chosen[name] = given.strip()
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"Give a move for {', '.join(missing)}")

    tasks = {name: game_flow.start_ai_move(game_id, name) for name in ai}
    while not all(t is None or t.done() for t in tasks.values()):
        if game_flow.waiting_questions(game_id):
            return "An AI companion is waiting for your answer:\n\n" + await look(
                game_id
            )
        await asyncio.sleep(POLL_SECONDS)
    for name, task in tasks.items():
        move = task.result() if task and task.exception() is None else None
        if not move:
            raise ValueError(f"{name}'s AI player couldn't decide; try again")
        chosen[name] = move
    return chosen


def _game(game_id: str) -> Game:
    state = game_flow.open_game(game_id)
    if state is None or not state.scenes:
        raise ValueError(f"No game under way with id {game_id}; try list_tables")
    return state


def _person(state: Game, hero: str) -> None:
    """The seat speaks only for people's heroes: AI companions act for themselves."""
    match = next((c for c in state.characters if _same_hero(hero, c.name)), None)
    if match is None:
        raise ValueError(f"No hero called {hero!r}")
    if match.played_by == "ai":
        raise ValueError(f"{match.name} is an AI companion and acts for itself")


def _same_hero(given: str, name: str) -> bool:
    given = given.strip().casefold()
    return given == name.casefold() or given == name.split()[0].casefold()
