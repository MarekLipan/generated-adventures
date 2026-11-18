"""Scenario templates and their opening locations."""

import logging

from ..knowledge.graph import WorldGraph
from ..knowledge.plot import (
    build_plot_graph,
    character_names,
    normalize_name,
    plot_size,
    render_dm_notes,
)
from ..llm import retry_on_overload, text_agent
from ..models import (
    GeneratedLocation,
    GeneratedLocationList,
    GeneratedScenarioTemplate,
    Location,
    ScenarioTemplate,
)
from ..prompts import (
    SCENARIO_SCALES,
    SCENARIO_THEMES,
    avoid_names_section,
)

logger = logging.getLogger(__name__)

# Follow-up requests asking the model to fix a plot that fails the checks.
MAX_PLOT_FIXES = 2


def _plot_instructions(scale: str) -> str:
    """How to write the plot graph, sized for the scale."""
    size = plot_size(scale)
    return f"""   - **locations** ({size.locations}): where scenes happen. Mark exactly ONE as `opening`.
     Connect them with `connected_to` so the party can travel; not every place needs to be
     reachable from the start (a clue can point to a hidden place).
   - **factions** ({size.factions}): groups with a secret goal; `rivals` are factions they oppose.
   - **npcs** ({size.npcs}): allies, neutrals and antagonists, each at a starting location, with a
     hidden motive. `knows` lists the secrets they could reveal.
   - **items** (0-4): objects that matter to the plot, either at a location or held by an NPC.
   - **secrets** ({size.key_secrets} with `key` true, plus 0-2 optional side secrets): the hidden
     truths the party uncovers. The key secrets ARE the mystery the main quest turns on. Use
     `depends_on` when one truth only makes sense after another.
   - **clues** ({size.clues}): concrete things the party finds. Each `reveals` one secret and is
     `found_via` one or more locations, NPCs or items; `points_to` says where it leads next.
   THREE-CLUE RULE: every key secret needs AT LEAST 3 clues, found via at least 2 DIFFERENT places,
   people or items, so the party can't get stuck on one missed clue.
   Every key secret must be uncoverable by a party that starts at the opening location and follows
   connections and clues.
"""


def _fix_prompt(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return f"""The plot you wrote has these problems:
{listed}

Return the complete scenario again with the problems fixed. Keep everything else the same
unless a fix needs it. Refer to every location, NPC, item and secret by its exact name."""


async def generate_scenario_template(
    existing_scenarios: list[ScenarioTemplate],
    theme: str = "any",
    scale: str = "any",
    avoid_names: list[str] | None = None,
) -> ScenarioTemplate:
    """Generates a complete new scenario template with contrastive prompting.

    Args:
        existing_scenarios: List of all existing scenario templates (both played and unplayed)
                          to ensure the new scenario is distinct and original
        theme: Genre steering key from SCENARIO_THEMES. When a specific genre is chosen,
               novelty is sought WITHIN that genre rather than by switching setting/era.
        scale: Stakes/scale steering key from SCENARIO_SCALES (local/heroic/epic), shaping
               how big the threat and scope are.

    Returns:
        ScenarioTemplate object with name, one_liner, and full DM notes
    """
    agent = text_agent(GeneratedScenarioTemplate)

    theme_key = theme if theme in SCENARIO_THEMES else "any"
    _label, theme_steering = SCENARIO_THEMES[theme_key]
    themed = bool(theme_steering)

    scale_key = scale if scale in SCENARIO_SCALES else "any"
    _scale_label, scale_steering = SCENARIO_SCALES[scale_key]

    logger.info(
        f"Generating new scenario template (theme={theme_key}, scale={scale_key}, "
        f"contrasting with {len(existing_scenarios)} existing scenarios)..."
    )

    theme_section = (
        f"\nGENRE / THEME — follow this closely:\n{theme_steering}\n" if themed else ""
    )
    scale_section = (
        f"\nSTAKES / SCALE — follow this closely:\n{scale_steering}\n"
        if scale_steering
        else ""
    )
    avoid_section = avoid_names_section(
        avoid_names,
        "- These character and place names are ALREADY USED by other adventures — do NOT "
        "reuse any of them or close variants:",
    )

    # Build contrastive prompt with existing scenarios
    contrastive_context = ""
    if existing_scenarios:
        scenario_summaries = []
        for i, scenario in enumerate(
            existing_scenarios[:10], 1
        ):  # Limit to 10 most recent
            scenario_summaries.append(
                f"**Scenario {i}: {scenario.name}**\n"
                f"Hook: {scenario.one_liner}\n"
                f"Times Played: {scenario.times_played}\n"
                f"DM Notes Preview: {scenario.dm_notes[:300]}..."
            )
        summaries = chr(10).join(scenario_summaries)

        if themed:
            # Stay in the chosen genre; find novelty WITHIN it (do not change era/world-type).
            contrastive_context = f"""
EXISTING SCENARIOS (make your new one a genuinely fresh adventure, but STAY in the genre above):

{summaries}

Keep the GENRE, era and world-type fixed — that is deliberate, not a limitation. Put ALL of your
originality into the things that actually make an adventure feel new:
- a distinct PLOT and story arc (never a reskin of an existing one),
- a different QUEST STRUCTURE (e.g. rescue, heist, mystery, escort, siege, ritual, hunt, exploration),
- fresh CHARACTERS and factions, and a new ANTAGONIST with their own motive,
- new KEY LOCATIONS and a different central CONFLICT and mood — still within the genre.
Do NOT reach for novelty by changing the setting type, era, or genre.
"""
        else:
            contrastive_context = f"""
EXISTING SCENARIOS (create something DISTINCTLY DIFFERENT):

{summaries}

CRITICAL: Your new scenario MUST differ in at least 3 major aspects:
1. Setting type/era (medieval village, space station, underwater city, floating islands, etc.)
2. Quest structure (rescue mission, mystery investigation, treasure hunt, political intrigue, survival, etc.)
3. Antagonist type (villain, natural disaster, curse, rival faction, internal conflict, etc.)
4. Tone/atmosphere (horror, heroic fantasy, noir mystery, comedy, epic, gritty, whimsical, etc.)
5. Core conflict (combat-focused, social/political, exploration, resource management, moral dilemma, etc.)

Analyze the patterns in existing scenarios and deliberately create something novel.
"""

    prompt = f"""
You are a creative fantasy adventure designer creating scenarios for a D&D-style tabletop RPG.
{theme_section}
{scale_section}
{contrastive_context}

Generate a COMPLETE scenario with the following components:

0. **genre**: A short 1-3 word genre/tone label for the scenario you are creating (e.g. "Classic
   Fantasy", "Dark Fantasy", "Fantasy Mystery", "Steampunk"). It must match the GENRE/THEME above
   when one is given.


1. **name**: A compelling, memorable scenario name (3-7 words)
   - Examples: "The Curse of Ravenmoor", "Heist at the Skyport", "Whispers from the Deep"

2. **one_liner**: A short, enticing hook (1-2 sentences) that attracts players WITHOUT spoiling the plot
   - Should create mystery, excitement, or intrigue
   - NO spoilers about villains, plot twists, or endings
   - Examples: 
     * "A cursed village where children vanish under the blood moon"
     * "Rival treasure hunters race to claim an artifact in ancient sky ruins"
     * "Political intrigue threatens to tear apart the kingdom's fragile peace"

3. **setting**: Detailed description of the world/locale (2-4 rich paragraphs)
   - Geography, climate, culture, history
   - Visual and atmospheric details

4. **main_quest**: What the party sets out to do and why it matters (1-2 paragraphs), as the
   party first hears it. Keep the hidden truths for the plot below.

5. **plot**: The hidden plot and its world, as linked lists. Everything refers to everything else
   by its exact name.
{_plot_instructions(scale_key)}
NAME & PLACE VARIETY (do not reuse names across adventures):
- Invent FRESH character and place names.
{avoid_section}- Draw on genuinely varied naming traditions and sound-shapes; avoid generic, repetitive fantasy
  names so different adventures don't feel same-y.

Create a scenario that is fresh, engaging, and distinctly different from existing ones.
Make it playable, fun, and full of opportunities for player choice and creativity.
"""

    result = await retry_on_overload(agent.run, prompt)
    generated = result.output
    graph, problems = build_plot_graph(generated.plot)
    for attempt in range(1, MAX_PLOT_FIXES + 1):
        if not problems:
            break
        logger.warning(
            f"Scenario plot has {len(problems)} problems, asking for a fix "
            f"({attempt}/{MAX_PLOT_FIXES}): {problems}"
        )
        result = await retry_on_overload(
            agent.run, _fix_prompt(problems), message_history=result.all_messages()
        )
        generated = result.output
        graph, problems = build_plot_graph(generated.plot)
    if problems:
        # Still playable as a story; the checks only matter once the per-turn rules
        # use the graph. Keep it, and say what's wrong.
        logger.warning(f"Keeping a scenario plot with problems: {problems}")

    # Log generated scenario
    logger.info("=== Scenario Template Generated ===")
    logger.info(f"Name: {generated.name}")
    logger.info(f"One-liner: {generated.one_liner}")
    logger.info(
        f"Plot graph: {len(graph.nodes)} nodes, {len(graph.facts)} facts, "
        f"{len(graph.of_type('secret'))} secrets, {len(graph.of_type('clue'))} clues"
    )

    dm_notes = render_dm_notes(generated.setting, generated.main_quest, graph)

    # Genre label: when a specific theme was chosen, that IS the genre; otherwise
    # use the tag the model assigned to what it actually produced.
    genre = _label if themed else (getattr(generated, "genre", "") or "").strip()

    # Create ScenarioTemplate object
    scenario_template = ScenarioTemplate(
        name=generated.name,
        genre=genre,
        scale=scale_key,
        one_liner=generated.one_liner,
        dm_notes=dm_notes,
        character_names=character_names(graph),
        plot_graph=graph,
    )

    logger.info(
        f"Genre: {genre} | Scale: {scale_key} | names: {len(scenario_template.character_names)}"
    )
    return scenario_template


async def generate_initial_locations(
    scenario_name: str,
    scenario_details: str | None = None,
    graph: WorldGraph | None = None,
) -> dict[str, Location]:
    """Generates initial set of locations for the adventure.

    Args:
        scenario_name: Name of the scenario
        scenario_details: Optional markdown details about the scenario
        graph: The game's story graph. When it has locations, those exact places
            get visual detail and keep their graph ids, instead of new ones being
            invented.

    Returns:
        Dictionary mapping location IDs to Location objects
    """
    if graph is not None and graph.of_type("location"):
        return await _detail_graph_locations(scenario_name, scenario_details, graph)

    agent = text_agent(GeneratedLocationList)

    logger.info(f"Generating initial locations for scenario: {scenario_name}")

    # Build context-aware prompt
    context_section = ""
    if scenario_details:
        context_section = f"""
SCENARIO CONTEXT:
{scenario_details}

Use the above scenario details to create locations that fit naturally into this world and support the plot/quest.

"""

    prompt = f"""
Generate 4-6 diverse and memorable locations for a fantasy adventure named '{scenario_name}'.
These locations will serve as settings for scenes throughout the adventure.

{context_section}For each location, provide:
- name: Memorable name (e.g., "The Crimson Tavern", "Shadowfen Swamp", "Dragon's Peak Summit")
- location_type: One of: indoor, outdoor, underground, aerial, aquatic, mystical
- description: Extensive physical description (3-5 sentences) including architecture/terrain, materials, scale, layout
- key_features: 3-5 distinctive features that make this location unique and memorable
- atmosphere: The general mood and feel (1-2 sentences)
- lighting_default: Default lighting conditions (e.g., "torch-lit", "moonlit", "bright daylight", "bioluminescent glow")

Make each location visually distinct and narratively useful. Include a mix of location types (indoor/outdoor/etc).
Ensure locations support different story beats: safe havens, dangerous areas, mysterious places, social hubs, etc.
"""
    result = await retry_on_overload(agent.run, prompt)
    generated_locations = result.output.locations

    logger.info(f"=== {len(generated_locations)} Initial Locations Generated ===")
    logger.info(f"Locations: {result.output.model_dump_json(indent=2)}")

    # Convert to Location objects with IDs
    locations_dict: dict[str, Location] = {}
    for gen_loc in generated_locations:
        location = Location(
            name=gen_loc.name,
            location_type=gen_loc.location_type,
            description=gen_loc.description,
            key_features=gen_loc.key_features,
            atmosphere=gen_loc.atmosphere,
            lighting_default=gen_loc.lighting_default,
        )
        locations_dict[location.id] = location
        logger.info(
            f"Created location '{location.name}' (ID: {location.id}, Type: {location.location_type})"
        )

    return locations_dict


async def _detail_graph_locations(
    scenario_name: str, scenario_details: str | None, graph: WorldGraph
) -> dict[str, Location]:
    """Visual detail for the story graph's own locations, keyed by their graph ids.

    Sharing ids means the graph and the image pipeline point at the same place.
    A location the model skips still gets a plain entry from the graph.
    """
    agent = text_agent(GeneratedLocationList)
    places = graph.of_type("location")
    logger.info(f"Detailing {len(places)} story graph locations for: {scenario_name}")
    listed = "\n".join(f"- {p.name}: {p.description}" for p in places)
    context = f"\nSCENARIO CONTEXT:\n{scenario_details}\n" if scenario_details else ""
    prompt = f"""
Add visual detail to the locations of a fantasy adventure named '{scenario_name}'.
These are the places its scenes happen in.
{context}
LOCATIONS (keep every name EXACTLY as written, one entry each, no new places):
{listed}

For each location, provide:
- name: the exact name from the list
- location_type: One of: indoor, outdoor, underground, aerial, aquatic, mystical
- description: Extensive physical description (3-5 sentences) including architecture/terrain, materials, scale, layout
- key_features: 3-5 distinctive features that make this location unique and memorable
- atmosphere: The general mood and feel (1-2 sentences)
- lighting_default: Default lighting conditions (e.g., "torch-lit", "moonlit", "bright daylight", "bioluminescent glow")

Make each location visually distinct, and true to its description above.
"""
    result = await retry_on_overload(agent.run, prompt)
    detailed: dict[str, GeneratedLocation] = {
        normalize_name(loc.name): loc for loc in result.output.locations
    }

    locations: dict[str, Location] = {}
    for place in places:
        gen = detailed.get(normalize_name(place.name))
        if gen is None:
            logger.warning(
                f"No visual detail for '{place.name}'; using its plot description"
            )
            locations[place.id] = Location(
                id=place.id,
                name=place.name,
                location_type="outdoor",
                description=place.description,
                atmosphere="",
                lighting_default="natural light",
            )
            continue
        locations[place.id] = Location(
            id=place.id,
            name=place.name,
            location_type=gen.location_type,
            description=gen.description,
            key_features=gen.key_features,
            atmosphere=gen.atmosphere,
            lighting_default=gen.lighting_default,
        )
    logger.info(f"Locations: {', '.join(loc.name for loc in locations.values())}")
    return locations
