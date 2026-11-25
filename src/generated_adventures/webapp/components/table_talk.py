"""At the table: what is said between scenes, before the party acts.

A person's hero can ask the game master about what they can see (from the hero's
question bank) or speak to a hero an AI companion or an agent plays. They do the
same from their side; when one speaks to a person's hero, the question waits
here, with a box to answer it, on every open page. The game master's answers are
canon: the next scene keeps to them.
"""

import logging

from nicegui import ui

from generated_adventures.core.models import GAME_MASTER, Scene, TableTalk
from generated_adventures.webapp.services import game_flow

logger = logging.getLogger(__name__)

TO_GAME_MASTER = "__gm__"
REFRESH_SECONDS = 1.0


def render_table_talk(game_id: str, scene: Scene, can_talk: bool) -> None:
    """The panel for a scene. On the current scene (``can_talk``) it follows what
    is said as it is said, and has the form for people to speak; agents and AI
    companions speak from their side."""
    if not scene.table_talk and not can_talk:
        return
    game_state = game_flow.get_game_state(game_id)
    people_here = bool(game_state) and any(
        c.played_by == "person" for c in game_state.characters
    )
    shown: list[tuple] = []

    def state() -> tuple:
        return tuple(
            (e.reply, game_flow.waiting_for_player(game_id, scene.id, i))
            for i, e in enumerate(scene.table_talk)
        )

    @ui.refreshable
    def said() -> None:
        shown[:] = [state()]
        if not scene.table_talk and can_talk:
            ui.label(
                "Before you act, ask the game master about what your hero can see, "
                "or talk it over with a companion."
                if people_here
                else "Nothing said yet."
            ).classes("text-sm fantasy-text-muted")
        for index, entry in enumerate(scene.table_talk):
            _render_entry(game_id, scene, index, entry)

    with ui.card().classes("fantasy-panel w-full max-w-4xl mb-4"):
        ui.label("🗣️ At the table").classes("text-h6 fantasy-text-gold")
        said()
        if can_talk:
            if people_here:
                _render_form(game_id, said.refresh)
            ui.timer(
                REFRESH_SECONDS, lambda: said.refresh() if [state()] != shown else None
            )


def _render_entry(game_id: str, scene: Scene, index: int, entry: TableTalk) -> None:
    to_gm = entry.to == GAME_MASTER
    verb = "asks the game master" if to_gm else f"to {entry.to}"
    with ui.column().classes("gap-0 w-full"):
        ui.label(f"{entry.speaker} {verb}: {entry.message}").classes("text-sm")
        who = "🎲 Game master" if to_gm else entry.to
        if entry.reply is not None:
            ui.label(f"{who}: {entry.reply}").classes("text-sm fantasy-text-gold pl-4")
        elif (
            game_flow.waiting_for_player(game_id, scene.id, index)
            and game_flow.played_by(game_id, entry.to) == "person"
        ):
            with ui.row().classes("w-full items-end gap-2 pl-4"):
                answer = ui.input(label=f"{entry.to}'s answer").classes("grow")
                ui.button(
                    "Answer",
                    on_click=lambda: game_flow.answer_player(
                        game_id, scene.id, index, answer.value or ""
                    ),
                )
        else:
            ui.label(f"{who}: …").classes("text-sm fantasy-text-muted pl-4")


def _render_form(game_id: str, redraw) -> None:
    state = game_flow.get_game_state(game_id)
    if state is None:
        return
    people = [c for c in state.characters if c.played_by == "person"]
    others = [c.name for c in state.characters if c.played_by != "person"]
    if not people:
        return

    def options(speaker: str) -> dict[str, str]:
        hero = next(c for c in people if c.name == speaker)
        left = hero.gm_questions
        gm = f"The game master ({left} question{'s' if left != 1 else ''} left)"
        return {TO_GAME_MASTER: gm} | {name: name for name in others}

    with ui.row().classes("w-full items-end gap-2"):
        speaker = ui.select(
            [c.name for c in people], value=people[0].name, label="As"
        ).classes("min-w-40")
        to = ui.select(options(people[0].name), value=TO_GAME_MASTER, label="To")
        to.classes("min-w-56")
        message = ui.input(placeholder="Is the window big enough to climb through?")
        message.classes("grow min-w-64")
        send = ui.button("Say it")

    speaker.on_value_change(lambda e: to.set_options(options(e.value)))

    async def say() -> None:
        text = (message.value or "").strip()
        if not text:
            return
        send.disable()
        try:
            if to.value == TO_GAME_MASTER:
                await game_flow.ask_game_master(game_id, speaker.value, text)
            elif await game_flow.say(game_id, speaker.value, to.value, text) is None:
                ui.notify(f"{to.value} answers when they can.")
            message.value = ""
        except ValueError as e:
            ui.notify(str(e), type="warning")
        except Exception as e:  # noqa: BLE001 - the turn itself is unaffected
            logger.warning(f"Table talk failed: {e}")
            ui.notify("No answer came back. Try again in a moment.", type="warning")
        finally:
            send.enable()
            to.set_options(options(speaker.value), value=to.value)
            redraw()

    send.on_click(say)
    message.on("keydown.enter", say)
