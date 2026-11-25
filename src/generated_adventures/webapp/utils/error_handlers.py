"""The error panel and loading indicator the UI steps share."""

import logging
from collections.abc import Callable

from nicegui import ui

from generated_adventures.webapp.services import game_flow

logger = logging.getLogger(__name__)


def show_api_error(
    container,
    error: Exception,
    title: str = "Error",
    message: str = "An error occurred",
    retry_callback: Callable | None = None,
):
    """Log a failed step and show it in the UI, with what it means for the players.

    A known text-model failure (the API busy, or unusable replies) is one log line,
    since core/llm.py has logged each try; anything else is a bug and gets the
    traceback.

    Args:
        container: The UI container to render the error in
        error: The exception that was raised
        title: Title for the error card
        message: User-friendly message explaining the error
        retry_callback: Optional callback function for retry button
    """
    hint = game_flow.failure_hint(error)
    if hint is None:
        logger.error(f"{title}: {error}", exc_info=error)
        hint = (
            "Something went wrong in the game itself; the details are in the log. "
            "Nothing was lost, so you can try again."
        )
    else:
        logger.error(f"{title}: {error}")

    container.clear()
    with container:
        with ui.card().classes("fantasy-panel border-2 border-red-500"):
            ui.label(f"⚠️ {title}").classes("text-h5 text-red-400 mb-4")
            ui.label(message).classes("text-gray-300 mb-2")
            ui.label(f"Error: {error}").classes("text-sm text-red-300 mb-4 font-mono")
            ui.label(hint).classes("text-gray-400 text-sm mb-4")

            if retry_callback:
                ui.button("🔄 Try Again", on_click=retry_callback).classes("mt-2")


def show_loading(
    container,
    title: str = "Loading...",
    message: str = "Please wait...",
    game_id: str | None = None,
):
    """Display a loading indicator in the UI.

    Args:
        container: The UI container to render the loading indicator in
        title: Title for the loading card
        message: Message to display while loading
        game_id: The game, to say when its game master is an agent
    """
    container.clear()
    with container:
        with ui.card().classes("fantasy-panel"):
            ui.label(title).classes("text-h5 mb-4")
            ui.spinner(size="lg")
            ui.label(message).classes("loading-message mt-4")
            if game_flow.agent_is_game_master(game_id):
                ui.label(
                    "🪑 The game master is an agent: the game waits for one at "
                    "the game master's chair (/gm/mcp)."
                ).classes("loading-message mt-2")
