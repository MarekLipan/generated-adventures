"""Hero-creation flow: art style -> per-player photo + archetype -> generated hero.

Replaces the old "generate 6 full characters, pick N" flow. Instead:
  1. The player picks a visual art style for the whole game (once).
  2. For each player, we show cheap scenario-tailored archetype cards. The player
     optionally uploads a profile photo, then picks an archetype.
  3. Only then do we spend a portrait render + a lore call to build that one hero,
     whose face resembles the uploaded photo (when provided).
  4. The player can rename or regenerate before confirming.

A seat a person doesn't play can instead be left to its player (the game's AI
player, or an agent at its seat), who chooses from the archetypes left; at a
table without people, every seat's player does (see game_flow).
"""

import asyncio
import logging
import pathlib
import re

from nicegui import ui

from generated_adventures.webapp.services import game_flow
from generated_adventures.webapp.utils import show_api_error, show_loading

from .character_display import render_character_cards
from .keep_open import keep_open
from .party import show_character_overview

logger = logging.getLogger(__name__)

_NAME_TITLE_WORDS = {"the", "of", "a", "an", "and"}


def _rename_in_text(text: str, old_name: str, new_name: str) -> str:
    """Replace an old character name with a new one throughout a lore string.

    Handles the full name ("Archivist Thaddeus" -> "Archivist Baxx") and also the
    bare personal name the lore tends to use ("Thaddeus" -> "Baxx"), so a renamed
    hero doesn't read as two different characters.
    """
    if not text or not old_name or old_name.strip() == new_name.strip():
        return text

    # Full name first (word-boundary, case-insensitive).
    text = re.sub(
        rf"\b{re.escape(old_name.strip())}\b",
        new_name.strip(),
        text,
        flags=re.IGNORECASE,
    )

    # Then map name tokens unique to the OLD name onto those unique to the NEW one
    # (e.g. "Thaddeus" -> "Baxx"), leaving shared titles like "Archivist" untouched.
    old_toks = [
        t
        for t in re.findall(r"[A-Za-z']+", old_name)
        if t.lower() not in _NAME_TITLE_WORDS
    ]
    new_toks = [
        t
        for t in re.findall(r"[A-Za-z']+", new_name)
        if t.lower() not in _NAME_TITLE_WORDS
    ]
    new_lower = {t.lower() for t in new_toks}
    old_lower = {t.lower() for t in old_toks}
    old_only = [t for t in old_toks if t.lower() not in new_lower]
    new_only = [t for t in new_toks if t.lower() not in old_lower]
    if old_only and new_only:
        repl = new_only[0]
        for tok in old_only:
            text = re.sub(rf"\b{re.escape(tok)}\b", repl, text, flags=re.IGNORECASE)
    return text


# Art styles offered at the start of a scenario. Keys must match core.models.ArtStyle.
ART_STYLE_OPTIONS = [
    (
        "painterly_hero",
        "🎨 Painterly Hero",
        "Bold, warm, hand-painted fantasy — like premium card art. Punchy and readable. (Default)",
    ),
    (
        "artstation_realism",
        "🖼️ ArtStation Realism",
        "Cinematic, semi-realistic and detailed. The strongest likeness when using your photo.",
    ),
]


def _seat_heading(game_state, seat: int, verb: str) -> tuple[str, str]:
    """The heading and intro for a seat: the people's heroes first, then AI
    companions, then Claude's heroes, then the heroes outside agents play."""
    kind, n, of = game_state.seat_kind(seat)
    if kind == "person":
        return (
            f"⚔️ {verb} Your Hero — Player {seat} of {game_state.players}",
            "Optionally upload a profile photo so your hero looks like you, "
            "then choose an archetype that fits the adventure.",
        )
    if kind == "ai":
        return (
            f"🤖 {verb} an AI Companion — {n} of {of}",
            "Choose a hero for the game's AI player. It plays like a person at "
            "the table: it knows only what your party has seen.",
        )
    if kind == "claude":
        return (
            f"🧠 {verb} a Hero for Claude — {n} of {of}",
            "Choose a hero for Claude to play. The game calls Claude in whenever "
            "the hero has something to do; it knows only what your party has seen.",
        )
    return (
        f"🪑 {verb} an Agent's Hero — {n} of {of}",
        "Choose a hero for an outside agent to play from its seat at the table "
        "(/seat/mcp). It sees only what your party has seen.",
    )


async def start_hero_creation(main_container, game_id: str):
    """Entry point: choose the art style, then build the party."""
    main_container.clear()
    with main_container:
        with ui.card().classes("fantasy-panel w-full max-w-3xl"):
            ui.label("🎨 Choose Your Art Style").classes("text-h4 mb-2")
            ui.label(
                "This sets the look of every portrait and scene in your adventure. "
                "If you upload a photo later, your hero will resemble you in this style."
            ).classes("text-sm fantasy-text-muted mb-6")

            with ui.column().classes("gap-4 w-full"):
                for style_key, title, desc in ART_STYLE_OPTIONS:
                    with ui.card().classes(
                        "scenario-card w-full hover:shadow-lg transition-shadow"
                    ):
                        ui.label(title).classes(
                            "text-h6 font-bold fantasy-text-gold mb-1"
                        )
                        ui.label(desc).classes("text-sm mb-3")
                        ui.button(
                            "Use This Style",
                            on_click=lambda _e=None, s=style_key: asyncio.create_task(
                                _on_style_chosen(main_container, game_id, s)
                            ),
                        ).classes("w-full")


async def _on_style_chosen(main_container, game_id: str, art_style: str):
    """Persist the chosen style, have the archetypes written, then choose heroes."""
    game_flow.set_art_style(game_id, art_style)
    await choose_heroes(main_container, game_id)


async def choose_heroes(main_container, game_id: str):
    """Have the archetypes written, then choose the heroes the party still
    needs: all of them, or those a restart of the app cut off."""
    show_loading(
        main_container,
        "🗺️ Preparing Heroes...",
        "The Dungeon Master is dreaming up heroes suited to this adventure...",
        game_id=game_id,
    )

    try:
        await game_flow.offer_archetypes(game_id)
    except Exception as e:
        show_api_error(
            main_container,
            error=e,
            title="Error Preparing Heroes",
            message="Could not generate hero archetypes for this scenario.",
            retry_callback=lambda: asyncio.create_task(
                choose_heroes(main_container, game_id)
            ),
        )
        return

    await continue_hero_creation(main_container, game_id)


async def continue_hero_creation(main_container, game_id: str):
    """The next seat to choose a hero for; once there is none, the seats left to
    their players choose, then the party is ready."""
    keep_open(game_id, main_container)
    seat = game_flow.next_seat_to_choose(game_id)
    if seat is not None:
        await create_hero_for_player(main_container, game_id, seat)
    elif game_flow.choosing_heroes(game_id):
        game_flow.open_choosing(game_id)
        _show_players_choosing(main_container, game_id)
    else:
        show_character_overview(main_container, game_id)


async def create_hero_for_player(
    main_container,
    game_id: str,
    seat: int,
    photo_holder: dict | None = None,
    choices: dict | None = None,
):
    """Show archetype cards + optional photo upload for one seat. Coming back
    to pick another archetype keeps the photo and choices already made."""
    game_state = game_flow.get_game_state(game_id)
    if not game_state:
        logger.error("Game state not found in create_hero_for_player")
        return

    title, intro = _seat_heading(game_state, seat, "Create")
    played_by = game_state.played_by_at(seat)
    # Photo bytes uploaded for this player (mutable holder shared with the handler).
    photo_holder = photo_holder or {"bytes": None, "suffix": ".jpg", "name": None}
    # The player's choices for this hero: gender (pronouns in the narration) and
    # apparent age (the text model never sees the photo, so it would guess).
    choices = choices or {"gender": "male", "age": "adult"}

    main_container.clear()
    with main_container:
        with ui.card().classes("fantasy-panel w-full"):
            ui.label(title).classes("text-h4 mb-2")
            ui.label(intro).classes("text-sm fantasy-text-muted mb-4")

            if played_by != "person":
                _let_them_choose_card(main_container, game_id, seat, played_by)

            # --- Photo upload (players only: a companion's face is invented) ---
            photo_card = ui.card().classes("w-full mb-6 p-4")
            photo_card.set_visibility(played_by == "person")
            with photo_card:
                ui.label("📸 Your Photo (optional)").classes(
                    "text-h6 fantasy-text-gold mb-2"
                )
                ui.label(
                    "A clear, front-facing photo works best. Skip this to get a "
                    "freshly-imagined hero face instead."
                ).classes("text-xs fantasy-text-muted mb-3")

                status_label = ui.label(
                    f"✓ Photo ready: {photo_holder['name']} — your hero will resemble you."
                    if photo_holder["bytes"]
                    else "No photo uploaded — your hero's face will be invented."
                ).classes("text-xs fantasy-text-muted mb-2")

                def _on_upload(e):
                    data = e.content.read()
                    photo_holder["bytes"] = data
                    photo_holder["name"] = e.name
                    suffix = pathlib.Path(e.name or "").suffix.lower()
                    photo_holder["suffix"] = suffix if suffix else ".jpg"
                    status_label.set_text(
                        f"✓ Photo ready: {e.name} — your hero will resemble you."
                    )
                    status_label.classes(replace="text-xs fantasy-text-gold mb-2")

                ui.upload(
                    on_upload=_on_upload,
                    on_rejected=lambda: ui.notify(
                        "Please upload an image file.", type="warning"
                    ),
                    auto_upload=True,
                    max_files=1,
                ).props('accept="image/*" flat').classes("w-full")

            # --- Gender (drives the narrator's pronouns for this hero) ---
            with ui.card().classes("w-full mb-6 p-4"):
                ui.label("⚧ Character Gender").classes("text-h6 fantasy-text-gold mb-2")
                ui.label(
                    "The Dungeon Master uses this so the story refers to your hero "
                    "with the right pronouns."
                ).classes("text-xs fantasy-text-muted mb-3")
                # A radio group (not ui.toggle) so the selected option is always
                # clearly indicated — the app's global button theme overrides the
                # segmented toggle's active-state highlight, hiding the selection.
                ui.radio(
                    {"male": "Male", "female": "Female", "nonbinary": "Non-binary"},
                    value=choices["gender"],
                ).props("inline color=amber").bind_value(choices, "gender")

            # --- Apparent age (the story and scene images otherwise guess it) ---
            with ui.card().classes("w-full mb-6 p-4"):
                ui.label("⏳ Character Age").classes("text-h6 fantasy-text-gold mb-2")
                ui.label(
                    "How old your hero looks, so the story and scene pictures "
                    "keep them the same age as their portrait."
                ).classes("text-xs fantasy-text-muted mb-3")
                ui.radio(game_flow.hero_age_options(), value=choices["age"]).props(
                    "inline color=amber"
                ).bind_value(choices, "age")

            # --- Archetype cards ---
            ui.label("🛡️ Choose an Archetype").classes("text-h5 fantasy-text-gold mb-3")
            with ui.grid(columns=2).classes("w-full gap-4"):
                for archetype in game_flow.archetypes_left(game_id):
                    with ui.card().classes("character-card w-full"):
                        ui.label(archetype.name).classes(
                            "text-h6 font-bold fantasy-text-gold"
                        )
                        ui.label(archetype.role).classes(
                            "text-xs stat-label mb-2 uppercase"
                        )
                        ui.label(archetype.hook).classes("text-sm mb-2")
                        with ui.expansion("Concept", icon="visibility").classes(
                            "w-full mb-2"
                        ):
                            ui.label(archetype.concept).classes("text-xs")
                        ui.button(
                            "⚔️ Choose This Archetype",
                            on_click=lambda _e=None, a=archetype: asyncio.create_task(
                                _do_generate_hero(
                                    main_container,
                                    game_id,
                                    seat,
                                    a,
                                    photo_holder,
                                    choices,
                                )
                            ),
                        ).classes("w-full mt-2")


def _let_them_choose_card(main_container, game_id: str, seat: int, played_by: str):
    """For a seat a person doesn't play: leave the choice to its player."""
    who = {
        "ai": "the AI player",
        "claude": "Claude",
    }.get(played_by, "the agent who sits down here")

    async def let_them_choose():
        game_flow.let_choose(game_id, seat)
        await continue_hero_creation(main_container, game_id)

    with ui.card().classes("w-full mb-6 p-4"):
        ui.label("🎲 Or Let Them Choose").classes("text-h6 fantasy-text-gold mb-2")
        ui.label(
            f"Leave this hero to {who}: it chooses from the archetypes left once "
            "you're done, and the Dungeon Master writes the hero."
        ).classes("text-xs fantasy-text-muted mb-3")
        ui.button(
            "🎲 Let Them Choose",
            on_click=lambda _e=None: asyncio.create_task(let_them_choose()),
        ).props("outline")


async def _do_generate_hero(
    main_container,
    game_id: str,
    seat: int,
    archetype,
    photo_holder: dict,
    choices: dict,
    custom_name: str | None = None,
):
    """Generate one hero from a chosen archetype and show a confirmation preview."""
    show_loading(
        main_container,
        "✨ Forging Your Hero...",
        f"Bringing '{archetype.name}' to life in your chosen style...",
        game_id=game_id,
    )

    # Persist the uploaded photo (once) so it can be used as a generation reference.
    photo_path = None
    if photo_holder.get("bytes"):
        try:
            photo_path = game_flow.save_player_photo(
                game_id,
                seat,
                photo_holder["bytes"],
                photo_holder.get("suffix", ".jpg"),
            )
        except Exception as e:
            logger.error(f"Failed to save player photo: {e}", exc_info=True)
            photo_path = None

    try:
        hero = await game_flow.write_hero(
            game_id,
            seat,
            archetype,
            gender=choices.get("gender", "unspecified"),
            age=choices.get("age", "unspecified"),
            name=custom_name,
            photo_path=photo_path,
        )
    except Exception as e:
        show_api_error(
            main_container,
            error=e,
            title="Error Forging Hero",
            message="The Dungeon Master stumbled while creating your hero.",
            retry_callback=lambda: asyncio.create_task(
                _do_generate_hero(
                    main_container,
                    game_id,
                    seat,
                    archetype,
                    photo_holder,
                    choices,
                    custom_name,
                )
            ),
        )
        return

    try:
        _show_hero_preview(
            main_container,
            game_id,
            seat,
            archetype,
            photo_holder,
            choices,
            hero,
            custom_name,
        )
    except RuntimeError as e:
        # The browser client can disappear during a long generation (e.g. a
        # dropped/reloaded connection). Nothing to render onto then — log and
        # exit quietly instead of surfacing an unhandled task exception.
        logger.warning(f"Hero preview skipped — UI client no longer connected: {e}")


def _show_hero_preview(
    main_container,
    game_id: str,
    seat: int,
    archetype,
    photo_holder: dict,
    choices: dict,
    hero,
    custom_name: str | None = None,
):
    """Preview a generated hero with rename / regenerate / confirm controls."""
    game_state = game_flow.get_game_state(game_id)
    title = _seat_heading(game_state, seat, "Meet")[0] if game_state else ""

    main_container.clear()
    with main_container:
        with ui.card().classes("fantasy-panel w-full max-w-4xl"):
            ui.label(title).classes("text-h4 mb-2")
            ui.label(f"Archetype: {archetype.name}").classes(
                "text-sm fantasy-text-muted mb-4"
            )

            # Large portrait preview — the party-card thumbnail alone is too small
            # to appreciate the full-resolution render.
            if hero.image_path:
                with ui.row().classes("w-full justify-center mb-4"):
                    ui.image(hero.image_path).classes(
                        "w-72 max-w-full rounded-lg shadow-lg"
                    )

            render_character_cards([hero], game_id)

            # Rename
            name_input = ui.input(label="Hero Name", value=hero.name).classes(
                "w-full max-w-md mt-4"
            )

            with ui.row().classes("gap-3 mt-4 w-full"):
                ui.button(
                    "✅ Confirm This Hero",
                    on_click=lambda _e=None: asyncio.create_task(
                        _confirm_hero(
                            main_container, game_id, seat, hero, name_input.value
                        )
                    ),
                ).classes("text-lg")
                (
                    ui.button(
                        "🔄 Regenerate",
                        on_click=lambda _e=None: asyncio.create_task(
                            _do_generate_hero(
                                main_container,
                                game_id,
                                seat,
                                archetype,
                                photo_holder,
                                choices,
                                # A name they typed stays; an invented one doesn't.
                                name_input.value
                                if custom_name or name_input.value != hero.name
                                else None,
                            )
                        ),
                    ).props("outline"),
                )
                ui.button(
                    "↩ Pick a Different Archetype",
                    on_click=lambda _e=None: asyncio.create_task(
                        create_hero_for_player(
                            main_container, game_id, seat, photo_holder, choices
                        )
                    ),
                ).props("flat")


async def _confirm_hero(main_container, game_id: str, seat: int, hero, final_name: str):
    """Lock in a hero and move on to the next seat or the party overview."""
    if final_name and final_name.strip():
        new_name = final_name.strip()
        old_name = hero.name
        if new_name != old_name:
            # Renaming only hero.name leaves the generated lore referring to the
            # old name, which makes the DM treat it as a second character. Rewrite
            # the name across the lore so the hero stays a single, consistent person.
            hero.backstory = _rename_in_text(hero.backstory, old_name, new_name)
            hero.appearance = _rename_in_text(hero.appearance, old_name, new_name)
            hero.personality = _rename_in_text(hero.personality, old_name, new_name)
        hero.name = new_name

    game_flow.cast_hero(game_id, seat, hero)
    await continue_hero_creation(main_container, game_id)


# --- The seats their players choose -----------------------------------------------


def _show_players_choosing(main_container, game_id: str):
    """Follow the seats left to their players until every hero is written. The
    person may still choose a hero for a seat whose player hasn't."""
    keep_open(game_id, main_container)
    main_container.clear()
    shown: list[tuple] = []
    with main_container:
        with ui.card().classes("fantasy-panel w-full max-w-3xl"):
            ui.label("🎲 The Players Choose Their Heroes").classes("text-h4 mb-2")
            ui.label(
                "Each of these heroes is chosen by its player from the archetypes "
                "left, then written by the Dungeon Master."
            ).classes("text-sm fantasy-text-muted mb-4")
            rows = ui.column().classes("w-full gap-3")

        def follow():
            if not game_flow.choosing_heroes(game_id):
                timer.cancel()
                show_character_overview(main_container, game_id)
                return
            statuses = game_flow.seats_left_to_players(game_id)
            now = [(s.seat, s.state, s.text) for s in statuses]
            if now == shown:
                return
            shown[:] = now
            game_state = game_flow.get_game_state(game_id)
            rows.clear()
            with rows:
                for status in statuses:
                    _seat_row(main_container, game_id, game_state, status)

        timer = ui.timer(1.0, follow)
        follow()


def _seat_row(main_container, game_id: str, game_state, status):
    label = _seat_label(game_state, status.seat)
    with ui.card().classes("w-full p-3"):
        ui.label(label).classes("text-h6 fantasy-text-gold")
        if status.state == "done":
            ui.label(f"✓ {status.text} is ready.").classes("text-sm")
            return
        if status.state == "writing":
            with ui.row().classes("items-center gap-2"):
                ui.spinner(size="sm")
                ui.label(
                    f"Chose {status.text}; the Dungeon Master is writing the hero..."
                    if status.text
                    else "The AI player is choosing..."
                ).classes("text-sm")
            return
        if status.state == "failed":
            ui.label(f"⚠️ {status.text}").classes("text-sm fantasy-accent-red")
        elif status.played_by == "claude":
            with ui.row().classes("items-center gap-2"):
                ui.spinner(size="sm")
                ui.label("Claude is choosing...").classes("text-sm")
        else:
            ui.label(
                "Waiting for an agent to sit down at /seat/mcp and choose."
            ).classes("text-sm fantasy-text-muted")

        async def choose_for_them():
            game_flow.choose_for(game_id, status.seat)
            await create_hero_for_player(main_container, game_id, status.seat)

        with ui.row().classes("gap-2 mt-2"):
            if status.state == "failed":
                ui.button(
                    "Try Again",
                    on_click=lambda _e=None: game_flow.retry_hero(game_id, status.seat),
                )
            ui.button(
                "Choose for Them",
                on_click=lambda _e=None: asyncio.create_task(choose_for_them()),
            ).props("flat")


def _seat_label(game_state, seat: int) -> str:
    """A seat a person doesn't play, as the choosing panel names it."""
    kind, n, of = game_state.seat_kind(seat)
    label = {"ai": "🤖 AI Companion", "claude": "🧠 Claude's Hero"}.get(
        kind, "🪑 Agent's Hero"
    )
    return f"{label} {n} of {of}"
