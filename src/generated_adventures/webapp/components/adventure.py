import asyncio
import logging
from dataclasses import dataclass

from nicegui import ui

from generated_adventures.core.config import settings
from generated_adventures.webapp.services import game_flow
from generated_adventures.webapp.utils import show_api_error, show_loading

from .character_changes import render_character_changes
from .character_display import render_character_cards
from .recap import show_recap_dialog
from .story_graph import open_story_graph_panel
from .story_map import open_story_map
from .table_talk import render_table_talk

logger = logging.getLogger(__name__)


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
                    prompt_type = prompt.type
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
                # Current scene - show interactive prompt
                # Get prompt information
                prompt = scene.prompt
                if not prompt:
                    # Fallback if no prompt data
                    prompt_type = "action"
                    prompt_text = "What do you do?"
                    target_character = None
                else:
                    prompt_type = prompt.type
                    prompt_text = prompt.prompt_text
                    target_character = prompt.target_character

                # Resolve concrete target(s). There is no faceless "party" actor:
                # every prompt is addressed to specific named character(s). If the
                # model left the target unset, fall back to the whole roster so each
                # player still acts as their own character (and a solo player is
                # always addressed by name, never as "the Party").
                party_names = [
                    c.name for c in (game_state.characters if game_state else [])
                ]
                targets = list(getattr(prompt, "target_characters", None) or [])
                targets = [t for t in targets if t]
                if not targets and target_character:
                    targets = [target_character]
                if not targets:
                    targets = party_names
                if not targets:
                    targets = ["You"]
                is_multi = len(targets) > 1

                # Display the prompt, addressed to the concrete character(s)
                ui.label(f"🎯 {', '.join(targets)}: {prompt_text}").classes(
                    "text-lg font-semibold mb-4 fantasy-text-gold"
                )
                render_table_talk(game_id, scene, can_talk=True)

                # Render appropriate input based on prompt type
                action_input = None
                character_dice_inputs = {}  # Per-character inputs when >1 acts
                party_choice_options = []  # Set for a party_choice (group fork)

                if prompt_type == "dice_check":
                    dice_display = (
                        prompt.dice_type if prompt and prompt.dice_type else "dice"
                    )
                    if is_multi:
                        ui.label(f"🎲 Each character rolls {dice_display}:").classes(
                            "text-sm fantasy-text-muted mb-3 stat-label"
                        )
                        for char_name in targets:
                            character_dice_inputs[char_name] = ui.number(
                                label=f"{char_name}'s Roll",
                                placeholder=f"Enter {char_name}'s dice result",
                                min=1,
                            ).classes("w-full mb-2")
                    else:
                        ui.label(
                            f"🎲 {targets[0]} rolls {dice_display} — enter the result:"
                        ).classes("text-sm fantasy-text-muted mb-3 stat-label")
                        action_input = ui.number(
                            label="Dice Result",
                            placeholder="Enter the sum of your dice roll",
                            min=1,
                        ).classes("w-full")

                elif prompt_type == "dialogue":
                    if is_multi:
                        ui.label(
                            "💬 Each character says their line (quotes added automatically):"
                        ).classes("text-sm fantasy-text-muted mb-3 stat-label")
                        for char_name in targets:
                            character_dice_inputs[char_name] = ui.input(
                                label=f"{char_name} says",
                                placeholder=f"What does {char_name} say?",
                            ).classes("w-full mb-2")
                    else:
                        ui.label(
                            f"💬 What does {targets[0]} say? (quotes added automatically)"
                        ).classes("text-sm fantasy-text-muted mb-3 stat-label")
                        action_input = ui.input(
                            label="Dialogue", placeholder="What do you say?"
                        ).classes("w-full")

                elif prompt_type == "party_choice" and prompt:
                    # PromptType turns a party_choice without options into an action.
                    party_choice_options = list(prompt.options or [])
                    ui.label("🧭 The party decides together — choose one:").classes(
                        "text-sm fantasy-text-muted mb-3 stat-label"
                    )

                else:  # action
                    if is_multi:
                        ui.label("⚔️ Each character describes their action:").classes(
                            "text-sm fantasy-text-muted mb-3 stat-label"
                        )
                        for char_name in targets:
                            character_dice_inputs[char_name] = ui.input(
                                label=f"{char_name}'s Action",
                                placeholder=f"What does {char_name} do?",
                            ).classes("w-full mb-2")
                    else:
                        ui.label(f"⚔️ What does {targets[0]} do?").classes(
                            "text-sm fantasy-text-muted mb-3 stat-label"
                        )
                        action_input = ui.input(
                            label="Action", placeholder="Describe your action"
                        ).classes("w-full")

                # AI companions answer for their own heroes. The players watch each
                # answer appear, and can type it in themselves if an AI player fails.
                # A party choice is the people's to make.
                ai_names = (
                    []
                    if prompt_type == "party_choice"
                    else game_flow.ai_heroes(game_id, targets)
                )
                ai_inputs = {
                    name: character_dice_inputs.get(name, action_input)
                    for name in ai_names
                }

                async def on_submit(_e=None, chosen=None):
                    # A party_choice submits the picked option directly.
                    if chosen is not None:
                        player_action = chosen
                    # Handle multi-character prompts (dice checks or actions)
                    elif character_dice_inputs:
                        # Format: "CharacterName1: value, CharacterName2: value"
                        responses = []
                        for char_name, input_field in character_dice_inputs.items():
                            if input_field.value is not None:
                                # For dice checks, convert to int; for actions, keep as string
                                value = (
                                    int(input_field.value)
                                    if prompt_type == "dice_check"
                                    else input_field.value
                                )
                                responses.append(f"{char_name}: {value}")
                        player_action = ", ".join(responses) if responses else ""
                    else:
                        player_input = action_input.value

                        # Format the input based on type
                        if prompt_type == "dialogue" and player_input:
                            player_action = f'"{player_input}"'
                        elif prompt_type == "dice_check" and player_input is not None:
                            player_action = str(int(player_input))
                        else:
                            player_action = player_input

                    # Show loading indicator
                    show_loading(
                        main_container,
                        "🎲 Generating Next Scene...",
                        "The Dungeon Master is crafting your story...",
                    )

                    try:
                        next_scene = await game_flow.advance_scene(
                            game_id, player_action
                        )
                        if next_scene:
                            render_scene(next_scene)
                        else:
                            main_container.clear()
                            with ui.card().classes("fantasy-panel"):
                                ui.label("📜 The Tale Concludes").classes("text-h5")
                                ui.label("No further scenes.").classes(
                                    "loading-message mt-2"
                                )
                    except Exception as e:
                        show_api_error(
                            main_container,
                            error=e,
                            title="Error Generating Scene",
                            message="The Dungeon Master encountered an issue while crafting the story.",
                            # The game is unchanged, so the same action can go again.
                            retry_callback=lambda: asyncio.create_task(
                                on_submit(chosen=player_action)
                            ),
                        )

                if party_choice_options:
                    with ui.column().classes("gap-2 w-full mt-4 mb-6"):
                        for opt in party_choice_options:
                            ui.button(
                                opt,
                                on_click=lambda _e=None, o=opt: asyncio.create_task(
                                    on_submit(chosen=o)
                                ),
                            ).classes("w-full")
                else:
                    submit = ui.button("⚔️ Submit", on_click=on_submit).classes(
                        "mt-4 mb-6 w-full"
                    )
                    if ai_inputs:
                        if len(ai_inputs) == len(targets):
                            submit.text = "▶ Continue"
                        _play_ai_companions(
                            game_id, prompt_type, ai_inputs, submit, main_container
                        )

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


def _play_ai_companions(game_id, prompt_type, ai_inputs, submit, container) -> None:
    """Let each AI companion fill in its hero's input, one after another. Before
    its move it may ask the game master or talk to the party; a question for a
    person's hero waits at the table for their answer."""
    submit.disable()
    for name, field in ai_inputs.items():
        field.disable()
        field.props(f'placeholder="🤖 {name} is thinking…" hint="🤖 AI player"')

    async def play() -> None:
        for name, field in ai_inputs.items():
            try:
                move = await game_flow.ai_move(game_id, name)
            except Exception as e:  # noqa: BLE001 - a person can still answer
                logger.warning(f"{name}'s AI player failed: {e}")
                move = None
            if move is None:
                field.enable()
                field.props(f'placeholder="Type the move for {name}"')
                with container:
                    ui.notify(
                        f"{name}'s AI player couldn't decide. Enter their move.",
                        type="warning",
                    )
                continue
            field.value = int(move) if prompt_type == "dice_check" else move
        submit.enable()

    asyncio.create_task(play())
