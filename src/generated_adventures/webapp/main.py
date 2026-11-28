"""Web application entry point wiring FastAPI and NiceGUI using modular components."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from nicegui import app as nicegui_app
from nicegui import ui

from generated_adventures.core import chair, claude_code, game_log, media
from generated_adventures.core.config import settings
from generated_adventures.core.models import MAX_HEROES
from generated_adventures.webapp.services import game_flow

from .components.resume import resume_game

# Component imports (UI flow steps)
from .components.scenarios import show_scenarios
from .components.story_graph import render_story_graph_page
from .mcp_gm import gm
from .mcp_seat import seat

# Show INFO logs from the game modules alongside Uvicorn's own output.
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
# The Gemini SDK logs "AFC is enabled" before every request; httpx already logs each.
logging.getLogger("google_genai.models").setLevel(logging.WARNING)
game_log.setup_app_log()
logger = logging.getLogger(__name__)

# MCP for agents such as Claude: seats at the table for heroes, /seat/mcp (see
# mcp_seat), and the game master's chair, /gm/mcp (see mcp_gm). Served on the
# app's own host (cli.py): on localhost, mcp refuses requests naming another
# host; with --host 0.0.0.0, agents on your network can sit down too.
MCP_HOST = os.environ.get("ADVENTURES_HOST", "127.0.0.1")
seat_app = seat.streamable_http_app(host=MCP_HOST)
gm_app = gm.streamable_http_app(host=MCP_HOST)

# Claude, summoned by the game, reaches the chair and the seats on this machine:
# for each of its game master's jobs, and whenever a hero it plays is needed.
_HERE = "127.0.0.1" if MCP_HOST in ("0.0.0.0", "::") else MCP_HOST
APP_URL = f"http://{_HERE}:{os.environ.get('ADVENTURES_PORT', '8000')}"
GM_ROLE = claude_code.Role("adventures-gm", f"{APP_URL}/gm/mcp", model="opus")
game_flow.claude_role = claude_code.Role(
    "adventures-seat", f"{APP_URL}/seat/mcp", model="sonnet"
)


async def _summon_game_master(prompt: str, conversation: str, resume: bool) -> str:
    return await claude_code.run(GM_ROLE, prompt, conversation, resume)


chair.GAME_MASTER.summon = _summon_game_master


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async with seat.session_manager.run(), gm.session_manager.run():
        yield


app = FastAPI(lifespan=lifespan)
app.mount("/seat", seat_app)
app.mount("/gm", gm_app)

# Mount static files directory for character images
# Generated media (portraits, scenes, narration). Saved games store URLs under
# /static, so the media folder is served there; the app's own CSS lives at /ui.
app.mount(
    media.MEDIA_URL_PREFIX, StaticFiles(directory=str(media.MEDIA_DIR)), name="media"
)
app.mount(
    "/ui", StaticFiles(directory=str(Path(__file__).parent / "static")), name="ui"
)


def _install_benign_error_filter() -> None:
    """Silence a harmless Windows asyncio ProactorEventLoop error.

    When a browser aborts a connection mid-transfer (common with ranged audio
    requests, hence the 206 responses), the Proactor loop tries to shut down an
    already-closed socket and logs a noisy 'Exception in callback
    _ProactorBasePipeTransport._call_connection_lost' traceback. It's cosmetic
    and doesn't affect the app; drop just that one so it doesn't clutter logs.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    default = loop.get_exception_handler()

    def handler(loop, context):
        exc = context.get("exception")
        handle = repr(context.get("handle", ""))
        if isinstance(
            exc, (ConnectionResetError, ConnectionAbortedError, OSError)
        ) and (
            "_call_connection_lost" in handle or "_ProactorBasePipeTransport" in handle
        ):
            return  # benign socket-shutdown race on a dropped client connection
        (default or loop.default_exception_handler)(context)

    loop.set_exception_handler(handler)


@nicegui_app.on_startup
async def _warm_up_models() -> None:
    """Load the image + TTS models in a background thread at startup.

    The FLUX model takes ~30-60s to load. Doing it lazily on the first request
    would block the event loop and drop the browser's websocket ("connection
    lost"). Warming it here, off the event loop, keeps the UI responsive and
    makes the first generation fast.
    """
    _install_benign_error_filter()
    logger.info("Warming up generation models in the background...")
    asyncio.create_task(asyncio.to_thread(media.warm_up_models))


def _count_row(label: str, hint: str, value: int) -> ui.number:
    """A number of heroes in the New Game dialog, with its label beside it in full."""
    with ui.row().classes("w-full items-center justify-between no-wrap"):
        with ui.column().classes("gap-0"):
            ui.label(label).classes("text-body1")
            ui.label(hint).classes("text-sm fantasy-text-muted")
        number = ui.number(value=value, min=0, max=MAX_HEROES, step=1, format="%d")
        number.props(f'dense outlined aria-label="{label}"').classes("w-20")
    return number


@ui.page("/")
def main_page():
    """Defines the user interface shell and delegates flow to component functions."""
    # Add custom CSS
    ui.add_head_html('<link rel="stylesheet" href="/ui/css/fantasy-theme.css">')
    ui.add_head_html(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?'
        "family=Cinzel:wght@400;600;700&"
        'family=EB+Garamond:ital,wght@0,400;0,500;1,400&display=swap" rel="stylesheet">'
    )

    # Set dark mode
    ui.dark_mode().enable()

    # Game Title - centered
    with ui.row().classes("w-full justify-center mb-8"):
        ui.label("⚔️ Generated Adventures ⚔️").classes("game-title")
    main_container = ui.column().classes("w-full items-center")

    async def new_game_dialog():
        """Dialog for new game setup then launches scenario selection."""
        with (
            ui.dialog() as dialog,
            ui.card().classes("fantasy-panel w-full max-w-md"),
        ):
            ui.label("⚔️ Begin Your Quest").classes("text-h5 mb-4")
            people = _count_row("Players", "Heroes you and your friends play", 1)
            ai = _count_row("AI heroes", "Heroes the AI plays beside you", 0)
            ui.label("Who runs the story and the AI heroes?").classes("text-body1 mt-2")
            run_by = ui.radio(
                {"claude": "Claude", "built-in": "Gemini"}, value="claude"
            )
            run_by.props("inline color=amber")
            with ui.expansion("Outside agents").classes("w-full"):
                ui.label(
                    "For AI agents of your own that connect to the game over MCP."
                ).classes("text-sm fantasy-text-muted")
                agents = _count_row("Their heroes", "One agent plays each hero", 0)
                agent_gm = ui.checkbox("An outside agent runs the story")

            def start(_e=None):
                counts = [int(i.value or 0) for i in (people, ai, agents)]
                if not 1 <= sum(counts) <= MAX_HEROES:
                    ui.notify(
                        f"A party has 1 to {MAX_HEROES} heroes, whoever plays them.",
                        type="warning",
                    )
                    return
                by_claude = run_by.value == "claude"
                dialog.submit(
                    (
                        counts[0],
                        0 if by_claude else counts[1],
                        counts[1] if by_claude else 0,
                        counts[2],
                        "agent" if agent_gm.value else run_by.value,
                    )
                )

            with ui.row().classes("gap-2 mt-4"):
                ui.button("Start Adventure", on_click=start)
                ui.button("Cancel", on_click=dialog.close)

        seats = await dialog
        if seats:
            people, companions, claude, agents, game_master = seats
            game_id = game_flow.create_new_game(
                people, companions, agents, game_master, claude
            )
            await show_scenarios(main_container, game_id)

    async def load_game_dialog():
        """Dialog to select and load a saved game."""
        saved_games = game_flow.list_saved_games()

        if not saved_games:
            with ui.dialog() as dialog, ui.card().classes("fantasy-panel"):
                ui.label("📜 No saved games found.").classes("text-lg")
                ui.button("OK", on_click=dialog.close).classes("mt-4")
            await dialog
            return

        with ui.dialog() as dialog, ui.card().classes("fantasy-panel"):
            ui.label("📜 Select a Quest to Resume").classes("text-h5 mb-4")

            def select_game(game_id: str):
                dialog.submit(game_id)

            for game_id, scenario_name, summary in saved_games:
                with ui.card().classes("w-full cursor-pointer mb-2"):
                    ui.button(
                        f"⚔️ {scenario_name}\n{summary}",
                        on_click=lambda _e=None, gid=game_id: select_game(gid),
                    ).classes("w-full")

            ui.button("Cancel", on_click=dialog.close).classes("mt-4")

        selected_id = await dialog
        if selected_id:
            loaded_game = game_flow.load_game(selected_id)
            if loaded_game:
                await resume_game(main_container, selected_id)

    with main_container:
        with ui.card().classes("fantasy-panel mt-8"):
            ui.label("Welcome, Adventurer!").classes("text-h4 mb-4 text-center")
            ui.label("Choose your path...").classes(
                "text-body1 fantasy-text-muted mb-6 text-center"
            )
            ui.button("⚔️ New Game", on_click=new_game_dialog).classes("text-lg w-64")
            ui.button("📜 Load Game", on_click=load_game_dialog).classes(
                "text-lg mt-4 w-64"
            )


if settings.STORY_GRAPH_DEBUG:

    @ui.page("/debug/graph")
    def sample_story_graph_page():
        """The story graph viewer on the hand-written sample adventure."""
        render_story_graph_page(game_flow.get_sample_story_graph, "Sample adventure")

    @ui.page("/debug/graph/{game_id}")
    def story_graph_page(game_id: str):
        """The story graph viewer for one game, following it as it's played."""
        render_story_graph_page(
            lambda: game_flow.get_story_graph(game_id),
            f"Game {game_id[:8]}",
            turn_log=lambda scene: game_flow.get_turn_log(game_id, scene),
        )


ui.run_with(app)
