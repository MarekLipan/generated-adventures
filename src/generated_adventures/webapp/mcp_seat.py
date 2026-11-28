"""Seats at the table: an agent, such as Claude, plays a hero from any MCP client.

A game is set up with heroes for agents (Character.played_by "agent"). While
its heroes are chosen, an agent may choose the hero of an agent's seat left to
its player, and sits in that seat once the game master has written it; or it
sits down in the seat of a hero the host chose. It plays that hero; several agents, from as
many sessions or machines, play several heroes, and the people and the game's AI
companions play the rest. One agent holds a seat at a time (by its MCP session);
it keeps the seat while it keeps coming back. A hero Claude plays is played
here too, by a run of Claude the game summons when the hero is needed, which
sits in its seat by a secret header (game_flow.SEAT_HEADER).

A seat sees what a player at the table sees, and nothing more: the scene, the
game master's prompt, what was said at the table, the party's story map (only
what the party has found) and the party's character sheets. It has no tool for
the story graph or the plot, so the information boundary is the tool list
itself. Its moves go into the same turn as everyone else's (game_flow): the
turn is played once every hero the prompt is for has moved. A dice check is
rolled by the game, because a model can't roll fairly.

It runs inside the web app (MCP over HTTP at /seat/mcp), so it shares live games
with the browser. Every tool is async, so it runs on the app's event loop. Text
only: it never returns pictures, which are made from player photos.
"""

import asyncio
import random

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

from generated_adventures.core.models import Game, Scene
from generated_adventures.mcp_pages import page
from generated_adventures.mcp_refusals import refusals
from generated_adventures.webapp.services import game_flow

DIE_SIDES = {"d6": 6, "d10": 10}
# How long look may wait for something new.
MAX_WAIT = 300  # seconds
WHO = {
    "person": "a person",
    "ai": "AI companion",
    "claude": "Claude, summoned by the game",
    "agent": "an agent",
}

seat = MCPServer(
    name="adventures-seat",
    title="Generated Adventures: a seat at the table",
    instructions=(
        "You play a hero in a tabletop adventure run by a game master. Start "
        "with list_tables. At a table whose heroes are being chosen, look and "
        "choose_hero; otherwise sit_down in a free agent's seat. Each scene, "
        "look, and before acting you may ask the game master about what your "
        "hero can see (questions are scarce) or talk to another hero. Then "
        "take_turn. The scene is played once every hero has moved: look with "
        "wait_seconds to wait for it. Play in character, for your own hero "
        "only; the game master decides what happens."
    ),
)
LOOKS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ACTS = ToolAnnotations(read_only_hint=False, open_world_hint=False)


@seat.tool(annotations=LOOKS)
@refusals
async def list_tables() -> str:
    """Games under way or being set up: id, scenario, where it stands, and each
    hero with who plays it. You can sit in an agent's seat that is free, or
    choose a hero where agents' heroes are still to be chosen."""
    lines = []
    for game_id, scenario, _summary in game_flow.list_saved_games():
        state = game_flow.load_game(game_id)
        if state is None:
            continue
        if game_flow.table_closed(game_id):
            where = "closed: nobody has it open"
        elif state.scenes:
            scene = state.scenes[-1]
            where = f"scene {scene.id} ({scene.game_status})"
        elif game_flow.choosing_heroes(game_id):
            free = game_flow.heroes_to_choose(game_id)
            where = "choosing heroes" + (
                f", {free} agent's hero(es) for you to choose" if free else ""
            )
        elif state.characters and len(state.characters) == state.heroes:
            where = "the party is ready, about to begin"
        else:
            continue
        heroes = []
        for c in state.characters:
            who = WHO[c.played_by]
            if c.played_by == "agent":
                taken = game_flow.seat_holder(game_id, c.name) is not None
                who += ", seat taken" if taken else ", seat free"
            heroes.append(f"{c.name} ({who})")
        lines.append(
            f"- {game_id}: {scenario}, {where}; heroes: {', '.join(heroes) or 'none yet'}"
        )
    return "\n".join(lines) or "No games under way. Start one in the web app."


@seat.tool(annotations=ACTS)
@refusals
async def sit_down(game_id: str, hero: str, ctx: Context) -> str:
    """Sit in the seat of a hero an agent plays, and look at the table."""
    _any_game(game_id)
    game_flow.take_seat(game_id, hero, _holder(ctx))
    return await look(game_id, ctx=ctx)


@seat.tool(annotations=ACTS)
@refusals
async def stand_up(game_id: str, hero: str, ctx: Context) -> str:
    """Leave a hero's seat for another agent."""
    game_flow.leave_seat(game_id, hero, _holder(ctx))
    return f"You left {hero}'s seat."


@seat.tool(annotations=LOOKS)
@refusals
async def look(game_id: str, ctx: Context, wait_seconds: int = 0, part: int = 1) -> str:
    """The table as your heroes see it: the scene, what the game master asks and
    of whom, who has moved, what was said at the table, questions waiting for
    your answer, your questions left for the game master, the story map and the
    party's sheets. With wait_seconds (300 at most), first waits for
    something new: the next scene, or a question for your hero. A long table
    comes in parts: look again with part for the next one. While nobody has the
    game open, says the table is closed.

    While the table's heroes are chosen: the setting, the archetypes left for
    agents to choose, and the party so far; waiting, for any change."""
    more = f"look(game_id={game_id!r}, part={{part}})"
    _any_game(game_id)
    if game_flow.table_closed(game_id):
        return game_flow.TABLE_CLOSED
    if part > 1:
        wait_seconds = 0
    if not _any_game(game_id).scenes:
        if wait_seconds > 0:
            await _wait_for_setup(game_id, ctx, min(wait_seconds, MAX_WAIT))
        state = _any_game(game_id)
        if not state.scenes:
            return page(_setup(state, ctx), part, more)
    mine = _mine(game_id, ctx)
    game_flow.open_turn(game_id)
    if wait_seconds > 0:
        await _wait_for_news(game_id, mine, min(wait_seconds, MAX_WAIT))
    return page(_table(_game(game_id), mine), part, more)


@seat.tool(annotations=ACTS)
@refusals
async def choose_hero(
    game_id: str,
    archetype: str,
    gender: str,
    age: str,
    ctx: Context,
    name: str | None = None,
) -> str:
    """While a table's heroes are chosen, choose the hero of a free agent's seat:
    one of the archetypes left (look lists them), the hero's gender (male,
    female or nonbinary) and apparent age (young, adult, middle-aged or older),
    and a name if you like (the game master names the hero otherwise). The game
    master writes the hero, and you sit in its seat."""
    picked = game_flow.choose_hero(game_id, _holder(ctx), archetype, gender, age, name)
    return (
        f"You chose {picked}. The game master is writing your hero: look with "
        "wait_seconds to meet them."
    )


@seat.tool(annotations=ACTS)
@refusals
async def ask_game_master(game_id: str, hero: str, question: str, ctx: Context) -> str:
    """Ask the game master about something your hero could see, hear or know
    right now, before you act. Uses one of the hero's scarce questions; the
    answer becomes part of the story."""
    _game(game_id)
    name = _yours(game_id, hero, ctx)
    return await game_flow.ask_game_master(game_id, name, question)


@seat.tool(annotations=ACTS)
@refusals
async def talk_to(game_id: str, hero: str, to: str, message: str, ctx: Context) -> str:
    """Say something to another hero, in character, to plan together. An AI
    companion answers at once; a person or an agent answers when they can, and
    look shows it."""
    _game(game_id)
    name = _yours(game_id, hero, ctx)
    reply = await game_flow.say(game_id, name, to, message)
    if reply is None:
        return f"Said. {to} answers when they can; look shows it."
    return f"{to}: {reply}"


@seat.tool(annotations=ACTS)
@refusals
async def answer(game_id: str, question: int, answer: str, ctx: Context) -> str:
    """Answer what another hero said to yours: `question` is its number in
    look's "Waiting for your answer"."""
    state = _game(game_id)
    scene = state.scenes[-1]
    if question not in game_flow.waiting_questions(game_id):
        raise ValueError(f"Nothing waits for an answer at [{question}]; look again")
    entry = scene.table_talk[question]
    _yours(game_id, entry.to, ctx)
    game_flow.answer_player(game_id, scene.id, question, answer)
    return f"{entry.to} answered {entry.speaker}."


@seat.tool(annotations=ACTS)
@refusals
async def take_turn(
    game_id: str,
    scene: int,
    ctx: Context,
    moves: dict[str, str] | None = None,
    choice: str | None = None,
) -> str:
    """Answer the game master's prompt for `scene`, the number look shows.

    moves: what each of your heroes the prompt is for does or says, by name,
    e.g. {"Mira Quill": "I ask Joss who lit the lantern."}; one or two
    sentences, first person, in character. Leave them out on a dice check: the
    game rolls. choice: on a party choice, one of the options word for word.
    The scene is played once every hero has moved."""
    state = _game(game_id)
    current = state.scenes[-1]
    if current.id != scene:
        raise ValueError(f"The story is at scene {current.id}, not {scene}; look again")
    if game_flow.turn_error(game_id) is not None:
        game_flow.retry_turn(game_id)
        return "The game master tries the next scene again. Look with wait_seconds."
    mine = _mine(game_id, ctx)
    if not mine:
        raise ValueError("You sit in no seat at this table: sit_down first")
    targets = game_flow.prompt_targets(game_id)
    prompt = current.prompt
    kind = prompt.type if prompt else "action"
    if kind == "party_choice":
        if not choice:
            raise ValueError("This is a party choice: give choice, one of the options")
        given = {targets[0]: choice}
    else:
        yours = [t for t in targets if t in mine]
        if not yours:
            raise ValueError(
                f"The prompt is for {', '.join(targets)}; none of them is yours"
            )
        if kind == "dice_check":
            sides = DIE_SIDES[(prompt.dice_type if prompt else None) or "d10"]
            given = {name: str(random.randint(1, sides)) for name in yours}
        else:
            moves = moves or {}
            given = {}
            for name in yours:
                move = next((m for k, m in moves.items() if _same(k, name)), "")
                if not move.strip():
                    raise ValueError(f"Give a move for {name}")
                given[name] = move
    try:
        game_flow.give_moves(game_id, scene, given)
    except game_flow.TurnTaken as e:
        raise ValueError(f"{e} Look again.") from e
    return _turn_status(game_id, given)


# --- What a seat sees ----------------------------------------------------------------


def _setup(state: Game, ctx: Context | None) -> str:
    """The table while its heroes are chosen, or the party ready to begin."""
    game_id = state.id
    me = _holder(ctx)
    mine = _mine(game_id, ctx)
    choosing = game_flow.choosing_heroes(game_id)
    parts = ["# The party is being made" if choosing else "# The party is ready"]
    setting = game_flow.public_setting(game_id)
    if setting:
        parts.append("## The setting\n" + setting)
    if mine:
        parts.append(f"You play {', '.join(mine)}.")
    for status in game_flow.seats_left_to_players(game_id):
        if status.holder != me:
            continue
        if status.state == "writing":
            parts.append(
                f"The game master is writing your hero ({status.text}); look with "
                "wait_seconds to meet them."
            )
        elif status.state == "failed":
            parts.append(
                f"Writing your hero failed: {status.text} The host can try again."
            )
    to_choose = game_flow.heroes_to_choose(game_id, me)
    if to_choose:
        left = "\n".join(
            f"- {a.name} ({a.role}): {a.hook}"
            for a in game_flow.archetypes_left(game_id)
        )
        parts.append(
            f"## Choose a hero (choose_hero)\n{to_choose} agent's hero(es) still to "
            f"choose. The archetypes left:\n{left}\n\nGive gender (male, female or "
            "nonbinary) and age (young, adult, middle-aged or older); a name if "
            "you like."
        )
    elif choosing:
        parts.append(
            "No agent's hero waits for a choice now: the host is choosing, or the "
            "game master is writing the heroes chosen. Look with wait_seconds."
        )
    else:
        parts.append(
            "The party is ready. The adventure begins when the host starts it in "
            "the web app; look with wait_seconds."
        )
    sheets = game_flow.character_sheets(game_id)
    if sheets:
        parts.append("## The party so far\n" + "\n\n".join(sheets))
    return "\n\n".join(parts)


async def _wait_for_setup(game_id: str, ctx: Context | None, wait: float) -> None:
    """Until the setup view changes, the adventure begins, or ``wait`` seconds."""
    before = _setup(_any_game(game_id), ctx)
    until = asyncio.get_running_loop().time() + wait
    while asyncio.get_running_loop().time() < until:
        state = _any_game(game_id)
        if state.scenes or _setup(state, ctx) != before:
            return
        if game_flow.table_closed(game_id):
            return
        await asyncio.sleep(game_flow.POLL_SECONDS)


def _table(state: Game, mine: list[str]) -> str:
    scene = state.scenes[-1]
    game_id = state.id
    parts = [f"# Scene {scene.id}", scene.text]
    if scene.game_status != "ongoing":
        parts.append(f"The adventure has ended: {scene.game_status}.")
        return "\n\n".join(parts)
    parts.append(
        f"You play {', '.join(mine)}."
        if mine
        else "You sit in no seat at this table: sit_down to play a hero."
    )
    parts.append(_prompt_lines(game_id, scene, mine))

    if scene.table_talk:
        talk = game_flow.format_table_talk(scene.table_talk)
        parts.append("## Said at the table\n" + talk)
        waiting = [
            f"- [{i}] {scene.table_talk[i].speaker} says to {scene.table_talk[i].to}: "
            f"{scene.table_talk[i].message} (reply with answer)"
            for i in game_flow.waiting_questions(game_id)
            if scene.table_talk[i].to in mine
        ]
        if waiting:
            parts.append("## Waiting for your answer\n" + "\n".join(waiting))

    if mine:
        parts.append(
            "## Your questions for the game master\n"
            + "\n".join(
                f"- {c.name}: {c.gm_questions} left"
                for c in state.characters
                if c.name in mine
            )
        )
    view = game_flow.party_view(game_id)
    if view:
        story_map, sheets = view
        parts += ["## Story map", story_map, "## The party", "\n\n".join(sheets)]
    return "\n\n".join(parts)


def _prompt_lines(game_id: str, scene: Scene, mine: list[str]) -> str:
    targets = game_flow.prompt_targets(game_id)
    prompt = scene.prompt
    kind = prompt.type if prompt else "action"
    lines = [
        f"## The game master asks {', '.join(targets)} ({kind}): "
        f"{prompt.prompt_text if prompt else 'What do you do?'}"
    ]
    if kind == "dice_check":
        lines.append("The game rolls the dice for your heroes when you take the turn.")
    elif kind == "party_choice" and prompt and prompt.options:
        lines.append("The party chooses one of:")
        lines += [f"- {option}" for option in prompt.options]
    if kind != "party_choice":
        for name in targets:
            move = game_flow.given_move(game_id, name)
            if name in mine:
                who, waiting = "you", "your move"
            else:
                who = WHO[game_flow.played_by(game_id, name) or "person"]
                waiting = "still deciding"
            lines.append(f"- {name} ({who}): {f'moved: {move}' if move else waiting}")
    status = _status(game_id)
    if status:
        lines.append(status)
    return "\n".join(lines)


def _status(game_id: str) -> str:
    error = game_flow.turn_error(game_id)
    if error is not None:
        hint = game_flow.failure_hint(error) or "Something went wrong."
        return f"Writing the next scene failed: {hint} take_turn again to retry."
    if game_flow.turn_playing(game_id):
        return "Every hero has moved: the game master is writing the next scene."
    if game_flow.turn_ready(game_id):
        return "Every hero has moved: the people go on when they are ready."
    return ""


def _turn_status(game_id: str, given: dict[str, str]) -> str:
    said = "; ".join(f"{name}: {move}" for name, move in given.items())
    missing = game_flow.missing_moves(game_id)
    if missing:
        return f"Your move is in ({said}). The turn waits for {', '.join(missing)}."
    if game_flow.turn_ready(game_id):
        return (
            f"Your move is in ({said}). Every hero has moved: the people at the "
            "table go on to the next scene when they are ready."
        )
    return (
        f"Your move is in ({said}). Every hero has moved: the game master is "
        "writing the next scene. Look with wait_seconds to see it."
    )


async def _wait_for_news(game_id: str, mine: list[str], wait: float) -> None:
    """Until the next scene, a question for one of ``mine``, a failed turn, or
    ``wait`` seconds."""
    scene = _game(game_id).scenes[-1]

    def asked() -> set[int]:
        return {
            i
            for i in game_flow.waiting_questions(game_id)
            if scene.table_talk[i].to in mine
        }

    before = asked()
    until = asyncio.get_running_loop().time() + wait
    while asyncio.get_running_loop().time() < until:
        if _game(game_id).scenes[-1].id != scene.id or asked() - before:
            return
        if game_flow.turn_error(game_id) is not None:
            return
        if game_flow.table_closed(game_id):
            return
        await asyncio.sleep(game_flow.POLL_SECONDS)


# --- Who is asking ---------------------------------------------------------------------


def _holder(ctx: Context | None) -> str:
    """The agent calling: a run of Claude the game summoned, by its seat's
    secret header, or else its MCP session. Without one (a direct call), "local"."""
    try:
        headers = ctx.headers if ctx is not None else None
    except ValueError:  # not inside a request
        headers = None
    headers = headers or {}
    return (
        headers.get(game_flow.SEAT_HEADER) or headers.get("mcp-session-id") or "local"
    )


def _mine(game_id: str, ctx: Context | None) -> list[str]:
    return game_flow.seated_heroes(game_id, _holder(ctx))


def _yours(game_id: str, hero: str, ctx: Context | None) -> str:
    """The name of ``hero`` if the caller sits in its seat; ValueError if not."""
    mine = _mine(game_id, ctx)
    name = next((m for m in mine if _same(m, hero)), None)
    if name is None:
        held = ", ".join(mine) or "no seat"
        raise ValueError(f"You don't sit in {hero}'s seat (you hold: {held})")
    return name


def _game(game_id: str) -> Game:
    """A game under way: ValueError for one still being set up."""
    state = _any_game(game_id)
    if not state.scenes:
        raise ValueError("The adventure hasn't begun yet; look to see the table")
    return state


def _any_game(game_id: str) -> Game:
    state = game_flow.load_game(game_id)
    if state is None:
        raise ValueError(f"No game with id {game_id}; try list_tables")
    return state


def _same(a: str, b: str) -> bool:
    """The same hero, by full name or first name ("Mira" for "Mira Quill")."""
    a, b = a.strip().casefold(), b.strip().casefold()
    return a == b or a == b.split()[0] or b == a.split()[0]
