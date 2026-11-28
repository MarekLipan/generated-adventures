"""Pydantic models for the game state."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from generated_adventures.core.knowledge.actions import ActionCheck
from generated_adventures.core.knowledge.graph import WorldGraph
from generated_adventures.core.knowledge.plot import GeneratedPlot
from generated_adventures.core.knowledge.turns import FactChange, GraphLog, TurnReport
from generated_adventures.core.shots import SHOTS, ShotName

# Type aliases for strict field validation
GameStatus = Literal["ongoing", "completed", "failed"]
PromptTypeEnum = Literal["dialogue", "action", "dice_check", "party_choice"]
DiceType = Literal["d6", "d10"]
HeroAge = Literal["young", "adult", "middle-aged", "older", "unspecified"]
# Who plays a hero: a person in the browser, the game's own AI player (the text
# model), Claude summoned by the game when the hero is needed, or an outside
# agent at the hero's seat over MCP.
PlayedBy = Literal["person", "ai", "claude", "agent"]
# Who runs the game: the game's own game master (the text model), Claude
# summoned by the game for each job, or an outside agent in the game master's
# chair over MCP.
GameMasterBy = Literal["built-in", "claude", "agent"]


class InventoryItem(BaseModel):
    """A carried item with a plain name and a clear, player-facing purpose.

    The purpose is what tells the player (and the DM) what the item is for and
    when to use it — the missing piece that made bare item names feel cryptic.
    """

    name: str = Field(
        ..., description="Short, plain item name (e.g. 'Clockwork Lockpicks')"
    )
    purpose: str = Field(
        "",
        description="One concise sentence: what the item does and when it helps in play "
        "(e.g. 'Opens mechanical locks and disarms clockwork traps').",
    )


def _coerce_inventory_item(v):
    """Accept a bare string as an item name (older saves / terse LLM output)."""
    if isinstance(v, str):
        return {"name": v, "purpose": ""}
    return v


# Inventory field element: a structured item, but tolerant of legacy string form.
InvItem = Annotated[InventoryItem, BeforeValidator(_coerce_inventory_item)]


class ImageSubject(BaseModel):
    """One figure/object in a scene illustration and what it is doing.

    The scene's shot (core/shots.py) gives each subject, in list order, its place
    in the frame; the renderer binds the subject's reference portrait to that place
    and this action, so characters can't end up swapped.
    """

    name: str = Field(
        ...,
        description="EXACT name of the character/NPC/object (as in assets_present or the party)",
    )
    action: str = Field(
        "",
        description="Short phrase for what THIS subject is doing/holding in the illustration, "
        "with their expression (e.g. 'leaning against a stack of crates, smirking', "
        "'holding out a sheet of papers, anxious').",
    )


def _coerce_image_subject(v):
    """Accept a bare name string as a subject with no stated action."""
    if isinstance(v, str):
        return {"name": v, "action": ""}
    return v


ImgSubject = Annotated[ImageSubject, BeforeValidator(_coerce_image_subject)]


def _coerce_shot(v):
    """An unknown shot name from the model means "no shot", not a failed scene."""
    return v if v in SHOTS else None


ArtStyle = Literal["painterly_hero", "artstation_realism"]


class Asset(BaseModel):
    """Represents an important NPC or object that should have consistent visual representation."""

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the asset",
    )
    name: str = Field(..., description="Name of the NPC or object")
    type: Literal["npc", "object"] = Field(
        ...,
        description="Type of asset: 'npc' for characters, 'object' for items/places",
    )
    description: str = Field(
        ...,
        description="Physical description of the NPC or object for visual consistency",
    )
    image_path: str | None = Field(
        None, description="Path to the generated asset image"
    )
    assigned_voice: str | None = Field(
        None,
        description="Kokoro voice id assigned to this NPC for narration, kept stable across scenes",
    )


class Location(BaseModel):
    """Represents a location where scenes take place, providing rich context for visual consistency."""

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the location",
    )
    name: str = Field(
        ...,
        description="Name of the location (e.g., 'The Crimson Tavern', 'Dragon's Peak Mountains')",
    )
    location_type: Literal[
        "indoor", "outdoor", "underground", "aerial", "aquatic", "mystical"
    ] = Field(
        ...,
        description="Type of location: indoor, outdoor, underground, aerial, aquatic, mystical",
    )
    description: str = Field(
        ...,
        description="Extensive physical description of the location including architecture, layout, materials, scale",
    )
    key_features: list[str] = Field(
        default_factory=list,
        description="List of distinctive features (e.g., 'massive oak beams', 'crystal chandelier', 'ancient runes')",
    )
    atmosphere: str = Field(
        ...,
        description="General mood and atmosphere (e.g., 'warm and welcoming', 'dark and foreboding', 'ethereal')",
    )
    lighting_default: str = Field(
        ...,
        description="Default lighting conditions (e.g., 'torch-lit', 'moonlit', 'bright daylight', 'bioluminescent')",
    )


class LocationReference(BaseModel):
    """References a location in a specific scene with scene-specific variations.

    These fields provide CONTEXT for the visual_description, not rigid directives.
    The visual_description will incorporate this location context naturally.
    """

    location_id: str = Field(..., description="ID of the Location being referenced")
    time_of_day: str | None = Field(
        None,
        description="Time of day variation (e.g., 'dawn', 'midday', 'dusk', 'night'). Provides context for lighting in visual_description.",
    )
    weather: str | None = Field(
        None,
        description="Weather conditions if outdoor (e.g., 'clear', 'rainy', 'stormy', 'foggy', 'snowing'). Provides context for atmosphere in visual_description.",
    )
    state_changes: list[str] = Field(
        default_factory=list,
        description="Specific changes to location state (e.g., 'tables overturned', 'doors broken', 'fire damage'). Context for visual_description.",
    )
    camera_angle: str | None = Field(
        None,
        description="Suggested camera perspective (e.g., 'wide establishing shot', 'close interior view', 'aerial view'). Suggestion for visual_description composition, not a strict requirement.",
    )
    focus_area: str | None = Field(
        None,
        description="Specific area to emphasize (e.g., 'the bar area', 'the throne', 'the entrance'). Suggestion for visual_description focus, not a strict requirement.",
    )


class ScenarioTemplate(BaseModel):
    """Represents a reusable scenario template that can be played multiple times."""

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the scenario template",
    )
    name: str = Field(..., description="Name of the scenario")
    genre: str = Field(
        "",
        description="Short genre/tone tag for the scenario (e.g. 'Classic Fantasy', 'Dark Fantasy')",
    )
    scale: str = Field(
        "",
        description="Stakes/scale key: 'grounded', 'heroic', 'epic', or '' (unspecified).",
    )
    character_names: list[str] = Field(
        default_factory=list,
        description="Named characters/NPCs/places this scenario uses, tracked so other scenarios "
        "don't reuse the same names.",
    )
    one_liner: str = Field(
        ...,
        description="Short enticing description (1-2 sentences) to attract players without spoilers",
    )
    dm_notes: str = Field(
        ...,
        description="Markdown DM notes: setting and main quest, then the plot rendered from plot_graph",
    )
    times_played: int = Field(
        default=0, description="Number of times this scenario has been played", ge=0
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="Timestamp when the scenario was generated",
    )
    last_played_at: datetime | None = Field(
        None, description="Timestamp when the scenario was last played"
    )
    plot_graph: WorldGraph = Field(
        ...,
        description="The plot as generated, with nothing discovered. Each game starts "
        "from a copy.",
    )


class Character(BaseModel):
    """Represents a single character in the game."""

    name: str
    gender: Literal["male", "female", "nonbinary", "unspecified"] = Field(
        "unspecified",
        description="Character's gender, so narration uses the correct pronouns. "
        "Player-chosen during hero creation.",
    )
    age: HeroAge = Field(
        "unspecified",
        description="The hero's apparent age, player-chosen during hero creation. "
        "The text model never sees a player's photo, so without it scenes guess.",
    )
    strength: int = Field(
        ..., description="Character's strength attribute", ge=0, le=20
    )
    intelligence: int = Field(
        ..., description="Character's intelligence attribute", ge=0, le=20
    )
    agility: int = Field(..., description="Character's agility attribute", ge=0, le=20)
    maximum_health: int = Field(..., description="Character's maximum health", ge=1)
    current_health: int = Field(..., description="Character's current health", ge=0)
    backstory: str = Field(
        ..., description="Character's background story and motivations"
    )
    appearance: str = Field(..., description="Physical description of the character")
    personality: str = Field(
        ..., description="Character's personality traits, mannerisms, and demeanor"
    )
    skills: list[str] = Field(
        default_factory=list,
        description="List of skills and abilities the character possesses",
    )
    inventory: list[InvItem] = Field(
        default_factory=list,
        description="Items the character carries, each with a name and a clear purpose",
    )
    image_path: str | None = Field(
        None, description="Path to the character's generated portrait"
    )
    archetype: str | None = Field(
        None,
        description="Name of the scenario archetype this hero was built from (e.g. 'The Infiltrator')",
    )
    player_photo_path: str | None = Field(
        None,
        description="Path to the player's uploaded profile photo used to shape this hero's likeness, if any",
    )
    assigned_voice: str | None = Field(
        None,
        description="Kokoro voice id assigned to this character for narrated dialogue, kept stable across scenes",
    )
    played_by: PlayedBy = Field(
        "person",
        description="Who plays this hero: a person, the game's AI player (an AI "
        "companion), Claude summoned by the game, or an outside agent at the "
        "hero's seat",
    )
    conversation: str | None = Field(
        None,
        description="For a hero Claude plays: its Claude Code conversation, "
        "resumed each time the game summons it",
    )
    gm_questions: int = Field(
        2,
        ge=0,
        description="Questions this hero may still ask the game master; one more "
        "every few scenes, up to a cap (see core.game)",
    )

    @model_validator(mode="before")
    @classmethod
    def _played_by_from_old_saves(cls, data):
        """Saves before 0.13 marked AI companions with played_by_ai."""
        if isinstance(data, dict) and "played_by_ai" in data:
            data = dict(data)
            if data.pop("played_by_ai") and "played_by" not in data:
                data["played_by"] = "ai"
        return data


def _options_always_written(schema: dict) -> None:
    """Make the text model write ``options`` every time, before ``prompt_text``.

    Gemini skips an optional field, and a party_choice written without its options
    puts them in prompt_text instead ("you can return to the docks, or ..., or
    ...") and often never stops, until the reply hits the output limit. Required
    in the schema only: in Python it still defaults to None.
    """
    schema.setdefault("required", []).append("options")


class PromptType(BaseModel):
    """Represents a prompt type for player interaction."""

    model_config = ConfigDict(json_schema_extra=_options_always_written)

    type: PromptTypeEnum = Field(
        ...,
        description="Type of prompt: 'dialogue', 'action', 'dice_check', or 'party_choice' "
        "(a shared group decision offered as a few fixed options).",
    )
    dice_type: DiceType | None = Field(
        None,
        description="Type of dice to roll if type is 'dice_check': 'd6' or 'd10'. Always single die roll.",
    )
    options: list[str] | None = Field(
        None,
        description="For type 'party_choice' ONLY: 2-4 short, distinct courses of action the whole "
        "party chooses between (e.g. ['Take the mountain pass', 'Follow the river road']). One is "
        "picked with a single click. Do NOT use for roleplay/dialogue — only genuine group forks. "
        "null for every other type.",
    )
    target_character: str | None = Field(
        None,
        description="Name of specific character being prompted. REQUIRED (not None) for single-character dice_check prompts. Can be used for dialogue/action to target a specific character. For multi-character prompts, use target_characters instead and set this to None.",
    )
    target_characters: list[str] | None = Field(
        None,
        description="List of character names for multi-character prompts (dice_check or action) where multiple specific characters act/roll simultaneously. When using this, set target_character to None.",
    )
    prompt_text: str = Field(
        ...,
        description="The question or instruction for the player(s): one or two short "
        "sentences. For a party_choice, the choices are in options, not here.",
    )

    @model_validator(mode="after")
    def validate_dice_check_targeting(self) -> "PromptType":
        """Ensure dice_check prompts have proper dice_type and target specified."""
        if self.type == "party_choice" and len(self.options or []) < 2:
            # Nothing to click: the players answer in their own words instead.
            self.type = "action"
            self.options = None
        if self.type == "dice_check":
            # Ensure dice_type is specified for dice checks
            if self.dice_type is None:
                raise ValueError(
                    "dice_check prompts must specify 'dice_type' (either 'd6' or 'd10')"
                )

            # For dice checks, we must have either target_character OR target_characters
            has_single_target = self.target_character is not None
            has_multi_target = (
                self.target_characters is not None and len(self.target_characters) > 0
            )

            if not has_single_target and not has_multi_target:
                raise ValueError(
                    "dice_check prompts must specify either 'target_character' (for single character) "
                    "or 'target_characters' (for multiple characters). Cannot have both as None."
                )

            if has_single_target and has_multi_target:
                raise ValueError(
                    "dice_check prompts cannot specify both 'target_character' and 'target_characters'. "
                    "Use only one: target_character for single character, target_characters for multiple."
                )

        return self


class TableTalk(BaseModel):
    """One exchange at the table between scenes: a question to the game master,
    or a word between heroes. The game master's answers are canon."""

    speaker: str = Field(..., description="The hero who spoke")
    to: str = Field(..., description="'the game master' or a hero's name")
    message: str
    reply: str | None = Field(None, description="None while a person hasn't answered")


GAME_MASTER = "the game master"


class Scene(BaseModel):
    """Represents a scene in the game, which can be expanded later."""

    id: int = Field(
        ..., description="Unique integer ID for the scene, ordered by creation"
    )
    text: str = Field(
        ..., description="Text content of the scene, can be markdown formatted"
    )
    prompt: PromptType | None = Field(
        None, description="Structured prompt data for player interaction"
    )
    image_path: str | None = Field(
        None, description="Path to an image representing the scene"
    )
    voiceover_path: str | None = Field(
        None, description="Path to a voiceover file for the scene"
    )
    visible_asset_ids: list[str] = Field(
        default_factory=list,
        description="List of asset IDs that are visible in this scene's image",
    )
    location_reference: LocationReference | None = Field(
        None,
        description="Reference to the location where this scene takes place, with scene-specific variations",
    )
    game_status: GameStatus = Field(
        default="ongoing",
        description="Status of the game: 'ongoing', 'completed' (victory), or 'failed' (game over)",
    )
    # Character changes that occurred in THIS scene only
    health_changes: list["CharacterHealthChange"] = Field(
        default_factory=list,
        description="Health changes that occurred in this scene",
    )
    inventory_changes: list["CharacterInventoryChange"] = Field(
        default_factory=list,
        description="Inventory changes that occurred in this scene",
    )
    skill_changes: list["CharacterSkillChange"] = Field(
        default_factory=list,
        description="Skill changes that occurred in this scene",
    )
    stat_changes: list["CharacterStatChange"] = Field(
        default_factory=list,
        description="Stat changes that occurred in this scene",
    )
    recap_text: str | None = Field(
        None,
        description="Cached AI-generated recap of all scenes up to and including this one",
    )
    shot: str | None = Field(
        None, description="How this scene's illustration was framed (see core/shots.py)"
    )
    summary: str | None = Field(None, description="One sentence on what happened")
    world_state: str | None = Field(
        None, description="The WORLD STATE the scene was written from"
    )
    gm_rolls: list[str] = Field(
        default_factory=list,
        description="The game master's own rolls for this scene, with what they "
        "decided (hidden checks, reactions)",
    )
    table_talk: list[TableTalk] = Field(
        default_factory=list,
        description="What was said at the table after this scene, before the "
        "party answered it",
    )
    action_check: ActionCheck | None = Field(
        None,
        description="What the player's action took for granted, and the notes the "
        "game master got for what the story graph rules out",
    )
    report: TurnReport | None = Field(
        None, description="What the game master reported this scene changed"
    )
    graph_log: GraphLog | None = Field(
        None,
        description="What the scene did to the story graph: accepted and rejected "
        "changes with reasons, and whether the scene was asked for again",
    )


MAX_HEROES = 6  # in a party, whoever plays them


class Game(BaseModel):
    """Represents the entire state of a single game instance."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    players: int = Field(..., description="Heroes played by people", ge=0)
    ai_companions: int = Field(
        0, ge=0, description="Heroes played by the game's AI player, created next"
    )
    claude_heroes: int = Field(
        0, ge=0, description="Heroes Claude plays, summoned by the game, created next"
    )
    agent_heroes: int = Field(
        0, ge=0, description="Heroes played by outside agents over MCP, created last"
    )
    game_master: GameMasterBy = Field(
        "built-in",
        description="Who runs the game: the built-in game master, Claude "
        "summoned by the game, or an outside agent",
    )
    scenario_id: str | None = Field(
        None, description="ID of the ScenarioTemplate being played"
    )
    art_style: ArtStyle = Field(
        default="painterly_hero",
        description="Visual art style for all generated imagery in this game",
    )
    characters: list[Character] = []
    scenes: list[Scene] = []
    player_actions: list[str] = []
    assets: dict[str, Asset] = Field(
        default_factory=dict,
        description="Dictionary mapping asset IDs to Asset objects for visual consistency tracking",
    )
    locations: dict[str, Location] = Field(
        default_factory=dict,
        description="Dictionary mapping location IDs to Location objects for visual consistency tracking",
    )
    world_graph: WorldGraph = Field(
        default_factory=WorldGraph,
        description="The story knowledge graph: hidden plot, world and timed facts. "
        "Copied from the scenario when the opening scene is generated.",
    )

    @model_validator(mode="after")
    def _has_a_party(self) -> "Game":
        if not 1 <= self.heroes <= MAX_HEROES:
            raise ValueError(f"A party has 1 to {MAX_HEROES} heroes")
        return self

    @property
    def heroes(self) -> int:
        """How many heroes the party has, whoever plays them."""
        return sum(n for _, n in self._seats())

    def played_by_at(self, seat: int) -> PlayedBy:
        """Who plays the hero created at ``seat`` (from 1): people's heroes come
        first, then AI companions, then Claude's heroes, then outside agents'."""
        return self.seat_kind(seat)[0]

    def seat_kind(self, seat: int) -> tuple[PlayedBy, int, int]:
        """Who plays ``seat``, which of theirs it is (from 1), and how many they
        play: ("ai", 2, 3) is the second of three AI companions."""
        before = 0
        for kind, count in self._seats():
            if seat <= before + count:
                return kind, seat - before, count
            before += count
        return "agent", seat - before, 0

    def _seats(self) -> list[tuple[PlayedBy, int]]:
        return [
            ("person", self.players),
            ("ai", self.ai_companions),
            ("claude", self.claude_heroes),
            ("agent", self.agent_heroes),
        ]


class GeneratedScenarioTemplate(BaseModel):
    """Represents AI-generated scenario template data."""

    name: str = Field(..., description="Name of the scenario")
    genre: str = Field(
        ...,
        description="A short (1-3 word) genre/tone label for THIS scenario as written "
        "(e.g. 'Classic Fantasy', 'Dark Fantasy', 'Fantasy Mystery', 'Steampunk').",
    )
    one_liner: str = Field(
        ...,
        description="Short enticing description (1-2 sentences) to attract players without spoilers",
    )
    setting: str = Field(
        ..., description="Description of the world/locale context (2-4 paragraphs)"
    )
    main_quest: str = Field(
        ...,
        description="What the party sets out to do and why it matters (1-2 paragraphs). "
        "Write it as the party first hears it: no hidden truths.",
    )
    plot: GeneratedPlot = Field(
        ...,
        description="The hidden plot and its world: locations, factions, NPCs, items, "
        "secrets and the clues that reveal them, linked by name",
    )


class NarrationSegment(BaseModel):
    """One contiguous chunk of a scene's narration, tagged with who voices it."""

    speaker: str = Field(
        ...,
        description="Who voices this segment: 'Narrator' for descriptive prose, or the exact name of the character/NPC speaking the quoted dialogue.",
    )
    text: str = Field(
        ...,
        description="The text to be read aloud for this segment. For dialogue, the spoken words WITHOUT surrounding quotation marks. Preserve the scene's original wording.",
    )
    gender: Literal["male", "female", "unknown"] = Field(
        default="unknown",
        description="Apparent gender of the speaker (for voice casting). Use 'unknown' for the Narrator or when unclear.",
    )


class GeneratedArchetype(BaseModel):
    """A scenario-tailored hero archetype offered to a player to pick from.

    Kept deliberately light: this is a cheap text-only option shown as a card.
    The expensive portrait and full lore are only generated after a player
    commits to an archetype.
    """

    name: str = Field(
        ...,
        description="Evocative archetype title fitting the scenario (e.g. 'The Infiltrator', 'Storm-Warden')",
    )
    role: str = Field(
        ...,
        description="Short role/party-function label (e.g. 'Stealth & sabotage', 'Front-line bruiser', 'Arcane support')",
    )
    hook: str = Field(
        ...,
        description="One enticing sentence describing the fantasy of playing this archetype in this scenario",
    )
    concept: str = Field(
        ...,
        description="Visual concept for the portrait: costume, equipment, silhouette, and vibe (2-3 sentences). No facial features — those come from the player's photo when provided. Do NOT put a hood, cowl, helmet or mask over the head/face — the portrait must show the face and hair clearly (they can wear one in later scenes).",
    )


class GeneratedArchetypeList(BaseModel):
    """A list of scenario-tailored archetypes for players to choose from."""

    archetypes: list[GeneratedArchetype]


class GeneratedCharacter(BaseModel):
    """Represents the generated data for a single character."""

    name: str = Field(..., description="The character's full name and title")
    strength: int = Field(..., description="Character's strength attribute (1-20)")
    intelligence: int = Field(
        ..., description="Character's intelligence attribute (1-20)"
    )
    agility: int = Field(..., description="Character's agility attribute (1-20)")
    current_health: int = Field(
        default=100,
        description="Character's current health points (0-100). Update this if character takes damage or is healed.",
    )
    backstory: str = Field(
        ...,
        description="A 2-3 sentence backstory explaining the character's history and motivations",
    )
    appearance: str = Field(
        ...,
        description="A 2-3 sentence physical description including clothing, build, and distinctive features",
    )
    personality: str = Field(
        ...,
        description="A 2-3 sentence description of the character's personality, mannerisms, and how they interact with others",
    )
    skills: list[str] = Field(
        ...,
        description="3-5 skills or abilities the character possesses (e.g., 'Lockpicking', 'Persuasion', 'Swordsmanship', 'Arcane Knowledge', 'Tracking')",
    )
    inventory: list[InvItem] = Field(
        ...,
        description="3-4 starting items. Give each a PLAIN, non-cryptic name AND a one-sentence "
        "purpose making clear what it does and when the player would use it. Prefer a few "
        "obviously-useful items (a weapon, a tool tied to a skill, one situational item) over "
        "flavorful-but-opaque trinkets.",
    )


class GeneratedLocation(BaseModel):
    """Represents a generated location for the LLM output."""

    name: str = Field(..., description="Name of the location")
    location_type: Literal[
        "indoor", "outdoor", "underground", "aerial", "aquatic", "mystical"
    ] = Field(..., description="Type of location")
    description: str = Field(
        ..., description="Extensive physical description of the location"
    )
    key_features: list[str] = Field(..., description="List of 3-5 distinctive features")
    atmosphere: str = Field(..., description="General mood and atmosphere")
    lighting_default: str = Field(..., description="Default lighting conditions")


class GeneratedLocationList(BaseModel):
    """Represents a list of generated locations."""

    locations: list[GeneratedLocation]


class CharacterHealthChange(BaseModel):
    """Represents a health change for a character in a scene."""

    character_name: str = Field(
        ..., description="Name of the character whose health changed"
    )
    health_change: int = Field(
        ...,
        description="Amount of health change. Negative for damage (e.g., -15), positive for healing (e.g., +20). Zero if no change.",
    )
    reason: str = Field(
        ...,
        description="Brief explanation of why health changed (e.g., 'goblin attack', 'healing potion', 'fall damage')",
    )


class CharacterInventoryChange(BaseModel):
    """Represents inventory changes for a character in a scene."""

    character_name: str = Field(
        ..., description="Name of the character whose inventory changed"
    )
    items_added: list[InvItem] = Field(
        default_factory=list,
        description="Items gained in this scene, each with a name AND a one-sentence purpose "
        "(what it does / when to use it).",
    )
    items_removed: list[str] = Field(
        default_factory=list,
        description="Names of items lost or consumed in this scene (e.g., ['Rope', 'Torch'])",
    )


class CharacterSkillChange(BaseModel):
    """Represents skill changes for a character in a scene."""

    character_name: str = Field(
        ..., description="Name of the character whose skills changed"
    )
    skills_learned: list[str] = Field(
        default_factory=list,
        description="New skills learned in this scene (rare, e.g., ['Advanced Lockpicking'])",
    )
    skills_lost: list[str] = Field(
        default_factory=list,
        description="Skills lost in this scene (very rare, e.g., due to curse or amnesia)",
    )


class CharacterStatChange(BaseModel):
    """Represents stat changes for a character in a scene."""

    character_name: str = Field(
        ..., description="Name of the character whose stats changed"
    )
    strength_change: int = Field(
        default=0,
        description="Change in strength (-20 to +20). Usually 0. Use only for permanent effects like curses, blessings, or major transformations.",
    )
    intelligence_change: int = Field(
        default=0,
        description="Change in intelligence (-20 to +20). Usually 0. Use only for permanent effects.",
    )
    agility_change: int = Field(
        default=0,
        description="Change in agility (-20 to +20). Usually 0. Use only for permanent effects.",
    )
    reason: str = Field(
        default="",
        description="Explanation for stat changes (required if any stat changed)",
    )


class AssetReference(BaseModel):
    """Reference to an asset (NPC or object) mentioned in the scene."""

    name: str = Field(
        ...,
        description="Name of the NPC or important object. MUST match existing asset name if already introduced, or provide new name for first appearance.",
    )
    type: Literal["npc", "object"] = Field(
        ...,
        description="Type: 'npc' for characters, 'object' for important items/places",
    )
    description: str = Field(
        ...,
        description="Physical description for visual generation. MUST be consistent with existing asset if reusing.",
    )
    is_visible: bool = Field(
        ...,
        description="True if this asset should appear in the scene image, False if only mentioned",
    )


class SceneSummary(BaseModel):
    """One-sentence summary of what happened in a specific scene."""

    scene_id: int = Field(
        ...,
        description="The scene ID this summary corresponds to",
    )
    summary: str = Field(
        ...,
        description="A concise one-sentence summary (15-20 words) of the key event or development in this scene. Focus on the main action, discovery, or decision.",
    )


class RecapResponse(BaseModel):
    """Response containing both overall recap narrative and individual scene summaries."""

    recap_text: str = Field(
        ...,
        description="The overall narrative recap (200-300 words) summarizing the adventure so far in an engaging, DM-style narration.",
    )
    scene_summaries: list[SceneSummary] = Field(
        ...,
        description="One-sentence summaries for each scene, in order. Use concise, punchy language that captures the essence of each scene.",
    )


class GeneratedScene(BaseModel):
    """Represents a generated scene with narrative and player prompt."""

    scene_text: str = Field(
        ...,
        description="The narrative text of the scene, describing what happens, what the players see, hear, and experience. Vivid but short: it is read aloud, so keep to the SCENE LENGTH rules.",
    )
    visual_description: str = Field(
        ...,
        description="A detailed visual description of the scene for image generation purposes ONLY (not shown to players). Describe the composition, camera angle, character positions and poses, lighting, atmosphere, environment details, and mood. If location_reference is provided, incorporate the location's description, key features, and any variations (time_of_day, weather, state_changes, camera_angle, focus_area) naturally into this description. Focus on visual elements that would make a compelling scene illustration. 3-5 sentences.",
    )
    prompt: PromptType = Field(
        ...,
        description="The prompt for player interaction following the scene",
    )
    health_changes: list[CharacterHealthChange] = Field(
        default_factory=list,
        description="List of health changes that occurred in THIS scene only. Include an entry for each character whose health changed (damage or healing). Empty list if no health changes.",
    )
    inventory_changes: list[CharacterInventoryChange] = Field(
        default_factory=list,
        description="List of inventory changes that occurred in THIS scene only. Include an entry for each character who gained or lost items. Empty list if no inventory changes.",
    )
    skill_changes: list[CharacterSkillChange] = Field(
        default_factory=list,
        description="List of skill changes that occurred in THIS scene only (rare). Include an entry for each character who learned or lost skills. Empty list if no skill changes.",
    )
    stat_changes: list[CharacterStatChange] = Field(
        default_factory=list,
        description="List of stat changes that occurred in THIS scene only (very rare). Include an entry for each character whose permanent stats changed due to curses, blessings, transformations, etc. Empty list if no stat changes.",
    )
    assets_present: list[AssetReference] = Field(
        default_factory=list,
        description="List of important NPCs and objects present in this scene. Include any significant characters or items that should have consistent visual representation. MUST reuse existing asset names when referring to already-introduced NPCs/objects.",
    )
    shot: Annotated[ShotName | None, BeforeValidator(_coerce_shot)] = Field(
        None,
        description="How the illustration is framed: one of the shot types listed in the "
        "rules. It places the image_subjects, in the order they are listed.",
    )
    image_subjects: list[ImgSubject] | None = Field(
        None,
        description="Art direction for the scene ILLUSTRATION: only the characters/NPCs/objects actually "
        "IN this one image's frame — a subset, chosen like a book illustrator framing the beat. For each, "
        "give the EXACT name (from assets_present or the party), a short action phrase for what THAT "
        "subject is doing/holding in frame, and its box in the composition. The renderer places each "
        "subject's reference portrait in its own box with its own action, which keeps characters from "
        "being swapped. Use an EMPTY list for a pure environment / establishing shot with no figures. "
        "Only these subjects are drawn and only their reference portraits are used (which also stops "
        "figures copying each other's look). Omit/null only if unsure.",
    )
    narration_segments: list[NarrationSegment] = Field(
        default_factory=list,
        description="The scene_text broken into ordered voiced-narration segments for a multi-voice audiobook. Descriptive prose -> speaker 'Narrator'; each piece of direct speech -> speaker = the exact name of the character/NPC saying it (dialogue text WITHOUT surrounding quotation marks), with a gender tag. Cover the ENTIRE scene_text in reading order, preserving wording. Do not invent new content.",
    )
    location_reference: LocationReference | None = Field(
        None,
        description="Reference to the location where this scene takes place. MUST reuse existing location ID if returning to a known location. The location context (including time_of_day, weather, state_changes, camera_angle, focus_area) provides input for the visual_description - incorporate these elements naturally when writing visual_description. Use variations to add diversity while maintaining location consistency.",
    )
    game_status: GameStatus = Field(
        default="ongoing",
        description="Status of the game: 'ongoing' (continue adventure), 'completed' (main quest fulfilled, party victorious), or 'failed' (all characters dead or quest failed). Set to 'failed' if ANY character reaches 0 health. Set to 'completed' only when the main quest objective is definitively achieved.",
    )
    clues_found: list[str] = Field(
        default_factory=list,
        description="Exact names of the clues (from WORLD STATE) the party "
        "discovers in THIS scene.",
    )
    secrets_revealed: list[str] = Field(
        default_factory=list,
        description="Exact names of every secret this scene states, confirms or makes "
        "plain to the players, even by accident. A hint that leaves it uncertain is "
        "not a reveal.",
    )
    fact_changes: list[FactChange] = Field(
        default_factory=list,
        description="Facts that started in THIS scene: deaths and destruction "
        "(status), changes of side (attitude), moves (located_in), items changing "
        "hands (held_by).",
    )
    summary: str = Field(
        "", description="One plain sentence on what happened in this scene."
    )
