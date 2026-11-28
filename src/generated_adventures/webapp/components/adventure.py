import asyncio
import logging
from dataclasses import dataclass

from nicegui import ui

from generated_adventures.core.config import settings
from generated_adventures.webapp.services import game_flow
from generated_adventures.webapp.utils import show_api_error, show_loading

from .character_changes import render_character_changes
from .character_display import render_character_cards
from .keep_open import keep_open
from .recap import show_recap_dialog
from .story_graph import open_story_graph_panel
from .story_map import open_story_map
from .table_talk import render_table_talk

logger = logging.getLogger(__name__)

# How often the page follows the turn.
REFRESH_SECONDS = 1.0


def render_scene_navigation(game_state, scene_index, render_scene_callback):
    """Render navigation buttons for moving between scenes.

    Args:
        game_state: The game state containing all scenes
        scene_index: Current scene index being viewed
        render_scene_callback: Function to call when navigating to a different scene
    """
    if game_state and len(game_state.scenes) > 1:
        ui.html('<div class="ornate-divider"></div>')
        with ui.row().classes("w-full max-w-4xl justify-between items-center mb-4"):
            # Previous scene button
            if scene_index > 0:
                ui.button(
                    "◀ Previous Scene",
                    on_click=lambda idx=scene_index - 1: render_scene_callback(
                        game_state.scenes[idx], idx
                    ),
                )
            else:
                # Invisible placeholder to maintain spacing
                ui.label("").classes("w-32")

            # Center column: Scene indicator and Recap button
            with ui.column().classes("items-center gap-2"):
                ui.label(
                    f"Scene {scene_index + 1} of {len(game_state.scenes)}"
                ).classes("text-center fantasy-text-gold")
                ui.button(
                    "📖 Recap",
                    on_click=lambda: show_recap_dialog(game_state, scene_index),
                ).classes("text-sm")

            # Next scene button (if not on the last scene)
            if scene_index < len(game_state.scenes) - 1:
                ui.button(
                    "Next Scene ▶",
                    on_click=lambda idx=scene_index + 1: render_scene_callback(
                        game_state.scenes[idx], idx
                    ),
                )
            else:
                # Invisible placeholder to maintain spacing
                ui.label("").classes("w-32")


@dataclass(frozen=True)
class _Ending:
    """Text and colors that differ between the victory and defeat screens."""

    panel: str
    title: str
    title_classes: str
    message_panel: str
    message_title: str
    message_title_classes: str
    message: str
    heroes: str
    heroes_classes: str
    scene_suffix: str


_VICTORY = _Ending(
    panel="fantasy-panel w-full max-w-4xl border-4 border-yellow-500 shadow-2xl",
    title="🏆 QUEST COMPLETED! 🏆",
    title_classes="text-h3 mb-4 text-yellow-400 text-center font-bold",
    message_panel="fantasy-panel w-full max-w-4xl bg-yellow-900/20",
    message_title="✨ The Adventure Concludes in Glory! ✨",
    message_title_classes="text-h5 text-center text-yellow-300 mb-4",
    message="Your party has successfully completed their quest. Their names will be remembered in legend!",
    heroes="👥 Victorious Heroes",
    heroes_classes="text-h6 mb-4 fantasy-text-gold text-center",
    scene_suffix="The Conclusion",
)
_DEFEAT = _Ending(
    panel="fantasy-panel w-full max-w-4xl border-4 border-red-500 shadow-2xl",
    title="💀 GAME OVER 💀",
    title_classes="text-h3 mb-4 text-red-400 text-center font-bold",
    message_panel="fantasy-panel w-full max-w-4xl bg-red-900/20",
    message_title="⚰️ The Party Has Fallen ⚰️",
    message_title_classes="text-h5 text-center text-red-300 mb-4",
    message="The adventure has ended in tragedy. Perhaps another band of heroes will take up the quest...",
    heroes="💀 Fallen Heroes",
    heroes_classes="text-h6 mb-4 text-red-400 text-center",
    scene_suffix="The End",
)


def render_game_ending(
    main_container, scene, game_state, scene_index, render_scene_callback, *, won: bool
):
    """Render the final screen: victory if the quest succeeded, otherwise defeat."""
    ending = _VICTORY if won else _DEFEAT
    main_container.clear()

    # Get scenario name from template
    scenario = game_flow.get_scenario_for_game(game_state.id)
    scenario_name = scenario.name if scenario else "Unknown Quest"

    with main_container:
        # Ending banner
        with ui.card().classes(ending.panel):
            # Scenario title
            ui.label(f"📜 {scenario_name}").classes(
                "text-h4 mb-2 fantasy-text-gold text-center"
            )
            ui.html('<div class="ornate-divider"></div>')

            # Ending title
            ui.label(ending.title).classes(ending.title_classes)

            # Final scene narrative
            ui.label(f"⚔️ Scene {scene.id} - {ending.scene_suffix}").classes(
                "text-h5 mb-4 fantasy-text-gold"
            )
            ui.markdown(scene.text).classes("markdown w-full text-left mb-6")

            # Voice-over if available
            if scene.voiceover_path:
                ui.html('<div class="ornate-divider"></div>')
                with ui.row().classes(
                    "items-center gap-3 mb-4 p-3 rounded-lg bg-gray-800/50"
                ):
                    ui.icon("volume_up", size="lg").classes("text-yellow-500")
                    ui.label("Final Narration:").classes(
                        "text-sm fantasy-text-gold font-semibold"
                    )
                    ui.audio(scene.voiceover_path).classes("flex-grow")
                ui.html('<div class="ornate-divider"></div>')

        # Display scene image if available
        if scene.image_path:
            ui.image(scene.image_path).classes(
                "w-full max-w-3xl rounded-lg shadow-lg mb-6"
            )

        # Scene navigation buttons
        render_scene_navigation(game_state, scene_index, render_scene_callback)

        # Ending message
        with ui.card().classes(ending.message_panel):
            ui.label(ending.message_title).classes(ending.message_title_classes)
            ui.label(ending.message).classes("text-center text-lg mb-4")

            ui.button(
                "🏠 Return to Main Menu", on_click=lambda: ui.navigate.to("/")
            ).classes("mx-auto")

        # Final party status
        if game_state and game_state.characters:
            ui.html('<div class="ornate-divider"></div>')
            ui.label(ending.heroes).classes(ending.heroes_classes)
            render_character_cards(game_state.characters, game_state.id)


async def start_adventure(main_container, game_id: str):
    keep_open(game_id, main_container)
    # State for scene navigation
    viewing_scene_index = {"value": None}  # None means show current/latest scene

    def render_scene(scene, scene_index=None):
        """Render a scene. If scene_index is provided, it's a historical scene being reviewed."""
        main_container.clear()

        # Get game state for scenario name and all scenes
        game_state = game_flow.get_game_state(game_id)
        if not game_state:
            logger.error(f"No game state found for game {game_id} in render_scene")
            return

        # Determine if this is a historical scene or the current scene
        is_current_scene = (
            scene_index is None or scene_index == len(game_state.scenes) - 1
        )

        # If scene_index wasn't provided, calculate it
        if scene_index is None:
            scene_index = len(game_state.scenes) - 1

        # Update viewing state
        viewing_scene_index["value"] = scene_index

        # Check if game has ended (victory or defeat)
        game_status = getattr(scene, "game_status", "ongoing")
        if game_status in ("completed", "failed"):
            render_game_ending(
                main_container,
                scene,
                game_state,
                scene_index,
                render_scene,
                won=game_status == "completed",
            )
            return

        # Continue with normal scene rendering for ongoing games
        with main_container:
            with ui.row().classes("self-end mb-2 gap-2"):
                if game_state and not game_state.world_graph.is_empty():
                    ui.button(
                        "🗺️ Story map", on_click=lambda: open_story_map(game_id)
                    ).props("flat dense")
                if settings.STORY_GRAPH_DEBUG:
                    ui.button(
                        "🕸️ Story graph",
                        on_click=lambda: open_story_graph_panel(game_id),
                    ).props("flat dense")

            # Cinematic establishing shot above the narrative
            if scene.image_path:
                with ui.element("div").classes("scene-banner w-full max-w-4xl mb-4"):
                    ui.image(scene.image_path).classes("w-full rounded-lg")

            with ui.card().classes("fantasy-panel w-full max-w-4xl"):
                # Scenario title at the top
                scenario = game_flow.get_scenario_for_game(game_id)
                scenario_name = scenario.name if scenario else "Unknown Quest"
                ui.label(f"📜 {scenario_name}").classes(
                    "text-h4 mb-2 fantasy-text-gold text-center"
                )
                ui.html('<div class="ornate-divider"></div>')

                # Scene content
                ui.label(f"⚔️ Scene {scene.id}").classes(
                    "text-h5 mb-4 fantasy-text-gold"
                )

                ui.markdown(scene.text).classes("markdown w-full text-left mb-6")

                # Voice-over audio player if available
                if scene.voiceover_path:
                    ui.html('<div class="ornate-divider"></div>')
                    with ui.row().classes(
                        "items-center gap-3 mb-4 p-3 rounded-lg bg-gray-800/50"
                    ):
                        ui.icon("volume_up", size="lg").classes("text-yellow-500")
                        ui.label("Scene Narration:").classes(
                            "text-sm fantasy-text-gold font-semibold"
                        )
                        ui.audio(scene.voiceover_path).classes("flex-grow")
                    ui.html('<div class="ornate-divider"></div>')

            # Display character changes from this scene
            render_character_changes(scene)

            # Scene navigation buttons
            render_scene_navigation(game_state, scene_index, render_scene)

            # Action input or player response display
            ui.html('<div class="ornate-divider"></div>')

            # For historical scenes, show what the player did
            if not is_current_scene:
                # Get prompt information
                prompt = scene.prompt
                if prompt:
                    prompt_text = prompt.prompt_text
                    target_character = prompt.target_character
                    target_label = (
                        f"{target_character}" if target_character else "Party"
                    )

                    # Display the original prompt
                    ui.label(f"🎯 {target_label}: {prompt_text}").classes(
                        "text-lg font-semibold mb-2 fantasy-text-gold"
                    )
                render_table_talk(game_id, scene, can_talk=False)

                # Display the player's action
                if scene_index < len(game_state.player_actions):
                    player_response = game_state.player_actions[scene_index]
                    with ui.card().classes("bg-gray-800/50 p-4 w-full max-w-4xl"):
                        ui.label("Player's Action:").classes(
                            "text-sm text-gray-400 mb-2"
                        )
                        ui.label(player_response).classes("text-lg text-white")

                # Skip the input rendering for historical scenes
            else:
                # Current scene: the prompt, the table, and the turn
                prompt = scene.prompt
                prompt_text = prompt.prompt_text if prompt else "What do you do?"
                targets = game_flow.prompt_targets(game_id)
                ui.label(f"🎯 {', '.join(targets)}: {prompt_text}").classes(
                    "text-lg font-semibold mb-4 fantasy-text-gold"
                )
                render_table_talk(game_id, scene, can_talk=True)
                _render_turn(game_id, scene, render_scene)

            # Party Status section - after action input
            game_state = game_flow.get_game_state(game_id)
            if game_state and game_state.characters:
                ui.html('<div class="ornate-divider"></div>')
                ui.label("👥 Party Status").classes("text-h6 mb-4 fantasy-text-gold")

                # Render character cards with expandable sections
                render_character_cards(game_state.characters, game_id)

    current = game_flow.get_current_scene(game_id)
    if not current:
        # Show loading indicator for opening scene generation
        show_loading(
            main_container,
            "🎲 Starting Your Adventure...",
            "The Dungeon Master is preparing the opening scene...",
            game_id=game_id,
        )

        try:
            await game_flow.generate_opening_scene(game_id)
            current = game_flow.get_current_scene(game_id)
        except Exception as e:
            show_api_error(
                main_container,
                error=e,
                title="Error Starting Adventure",
                message="The Dungeon Master encountered an issue while preparing the opening scene.",
                retry_callback=lambda: asyncio.create_task(
                    start_adventure(main_container, game_id)
                ),
            )
            return

    if current:
        render_scene(current)
    else:
        main_container.clear()
        with main_container:
            with ui.card().classes("fantasy-panel"):
                ui.label("⚠️ Unable to Start").classes("text-h5")
                ui.label("Unable to start the adventure: no scene available.").classes(
                    "loading-message mt-2"
                )


def _render_turn(game_id: str, scene, render_scene) -> None:
    """The current prompt's answer: a field for each person's hero, the AI
    companions' and agents' moves as they come in, and the turn as it goes on.

    The turn belongs to the game (game_flow), not to this page: moves from the
    seats and the game's AI player count as soon as they're given, and the turn
    is played once every hero has moved, wherever the last move came from. The
    page follows it, so a table of agents can be watched.
    """
    game_flow.open_turn(game_id)
    state = game_flow.get_game_state(game_id)
    prompt = scene.prompt
    kind = prompt.type if prompt else "action"
    targets = game_flow.prompt_targets(game_id)
    dice = prompt.dice_type if prompt and prompt.dice_type else "dice"
    people_here = bool(state) and any(c.played_by == "person" for c in state.characters)
    area = ui.column().classes("w-full max-w-4xl gap-2")
    keep_open(game_id, area)
    fields: dict = {}
    others: dict[str, ui.label] = {}
    retries: dict[str, ui.button] = {}  # for Claude's heroes it couldn't move
    shown = {"phase": "moves"}

    def give(moves: dict[str, str]) -> None:
        try:
            game_flow.give_moves(game_id, scene.id, moves)
            if kind == "party_choice":  # a person chose: no need to ask again
                game_flow.play_turn(game_id, scene.id)
        except game_flow.TurnTaken as e:
            ui.notify(str(e), type="info")
        except ValueError as e:
            ui.notify(str(e), type="warning")
        follow()

    with area:
        if kind == "party_choice":
            options = list(prompt.options or []) if prompt else []
            if people_here:
                ui.label("🧭 The party decides together — choose one:").classes(
                    "text-sm fantasy-text-muted mb-3 stat-label"
                )
                for option in options:
                    ui.button(
                        option, on_click=lambda _e=None, o=option: give({targets[0]: o})
                    ).classes("w-full")
            else:
                ui.label("🧭 The party chooses one of: " + "; ".join(options)).classes(
                    "text-sm fantasy-text-muted"
                )
        else:
            for name in targets:
                who = game_flow.played_by(game_id, name)
                if who == "person":
                    fields[name] = _move_field(kind, name, dice)
                elif who == "ai":
                    field = _move_field(kind, name, dice)
                    field.disable()
                    field.props(
                        f'placeholder="🤖 {name} is thinking…" hint="🤖 AI player"'
                    )
                    fields[name] = field
                elif who == "claude":
                    with ui.row().classes("items-center gap-2"):
                        others[name] = ui.label(
                            f"🧠 {name}: Claude is deciding"
                        ).classes("text-sm fantasy-text-muted")
                        retries[name] = ui.button(
                            "Ask Claude again",
                            on_click=lambda _e=None, n=name: (
                                game_flow.retry_claude(game_id, n),
                                follow(),
                            ),
                        ).props("flat dense")
                        retries[name].set_visibility(False)
                else:
                    others[name] = ui.label(
                        f"🪑 {name}: waiting for its agent"
                    ).classes("text-sm fantasy-text-muted")
            if any(game_flow.played_by(game_id, n) == "person" for n in fields):
                ui.button(
                    "⚔️ Submit",
                    on_click=lambda: give(
                        {
                            name: str(int(f.value) if kind == "dice_check" else f.value)
                            for name, f in fields.items()
                            if f.enabled and f.value not in (None, "")
                        }
                    ),
                ).classes("mt-4 mb-6 w-full")
        status = ui.label("").classes("loading-message")
        with ui.row().classes("items-center gap-3 w-full") as going_on:
            thinking = ui.spinner(size="md")
            next_button = ui.button(
                "Next scene ▶",
                on_click=lambda: (game_flow.play_turn(game_id, scene.id), follow()),
            ).classes("flex-grow text-lg next-scene")
        # People confirm the next scene whenever somebody else moves too.
        others_move = any(game_flow.played_by(game_id, n) != "person" for n in targets)

    def follow() -> None:
        """Bring the page up to date with the turn."""
        current = game_flow.get_current_scene(game_id)
        if current is not None and current.id != scene.id:
            timer.cancel()
            render_scene(current)
            return
        error = game_flow.turn_error(game_id)
        if error is not None:
            if shown["phase"] != "error":
                shown["phase"] = "error"
                area.clear()
                with area:
                    hint = game_flow.failure_hint(error)
                    ui.label("⚠️ The next scene couldn't be written.").classes("text-h6")
                    ui.label(hint or f"Error: {error}").classes("loading-message")
                    ui.button(
                        "🔄 Try again",
                        on_click=lambda: (game_flow.retry_turn(game_id), follow()),
                    )
            return
        if game_flow.turn_playing(game_id):
            if shown["phase"] != "playing":
                shown["phase"] = "playing"
                area.clear()
                with area:
                    ui.spinner(size="lg")
                    ui.label("🎲 The game master is writing the next scene...").classes(
                        "loading-message"
                    )
                    if note := game_flow.game_master_note(game_id):
                        ui.label(note).classes("loading-message")
            return
        for name, field in fields.items():
            move = game_flow.given_move(game_id, name)
            if move is not None:
                field.value = int(move) if kind == "dice_check" else move
                field.disable()
            elif game_flow.played_by(game_id, name) == "ai" and not field.enabled:
                if game_flow.ai_move_failed(game_id, name):
                    field.enable()
                    field.props(f'placeholder="Type the move for {name}"')
                    ui.notify(f"{name}'s AI player couldn't decide. Enter their move.")
        for name, label in others.items():
            move = game_flow.given_move(game_id, name)
            failed = game_flow.claude_failure(game_id, name)
            icon = "🧠" if name in retries else "🪑"
            if move is not None:
                label.text = f"{icon} {name}: {move}"
            elif failed is not None:
                label.text = f"⚠️ {name}: Claude couldn't move: {failed[:200]}"
            elif name in retries:
                label.text = f"🧠 {name}: Claude is deciding"
            elif game_flow.seat_holder(game_id, name) is not None:
                label.text = f"🪑 {name}: its agent is deciding"
            if name in retries:
                retries[name].set_visibility(move is None and failed is not None)
        missing = game_flow.missing_moves(game_id)
        ready = game_flow.turn_ready(game_id)
        # On a party choice the options are the buttons, until an agent has chosen.
        going_on.set_visibility(
            people_here and (ready or (kind != "party_choice" and others_move))
        )
        next_button.set_enabled(ready)
        waiting_for_others = any(
            game_flow.played_by(game_id, n) != "person" for n in missing
        )
        thinking.set_visibility(waiting_for_others)
        if ready:
            chosen = game_flow.given_move(game_id, targets[0])
            status.text = (
                f"The party's choice: {chosen}. Go on when you're ready."
                if kind == "party_choice"
                else "Every move is in. Go on when you're ready."
            )
        else:
            status.text = f"Waiting for {', '.join(missing)}." if missing else ""

    timer = ui.timer(REFRESH_SECONDS, follow)
    follow()


def _move_field(kind: str, name: str, dice: str):
    """The input for one hero's move."""
    if kind == "dice_check":
        return ui.number(
            label=f"{name}'s roll ({dice})",
            placeholder=f"Enter {name}'s dice result",
            min=1,
        ).classes("w-full mb-2")
    if kind == "dialogue":
        return ui.input(
            label=f"{name} says (quotes added automatically)",
            placeholder=f"What does {name} say?",
        ).classes("w-full mb-2")
    return ui.input(
        label=f"{name}'s action", placeholder=f"What does {name} do?"
    ).classes("w-full mb-2")
