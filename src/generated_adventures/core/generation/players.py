"""AI companions: an agent plays one hero, as a player at the table would.

It sees what the players see: the setting, the scenes so far and its own
character sheet. Its tools give it the party's story map (only what the party
has found, see core.knowledge.view), the party's character sheets and, on a dice
check, a die to roll. It never gets the DM notes, WORLD STATE or anything the
party hasn't found, so it plays without knowing the plot.

The game keeps the die's result: whatever the agent writes after rolling, its
move on a dice check is the number the tool rolled.
"""

import logging
import random
from collections.abc import Callable

from pydantic import BaseModel, Field

from .. import game_log
from ..character_updates import format_inventory
from ..llm import call_with_retries, text_agent
from ..models import Character, PromptType, Scene
from ..prompts import build_player_prompt

logger = logging.getLogger(__name__)

# Scenes the agent reads in full; earlier ones as their one-line summaries.
SCENES_IN_FULL = 3
DIE_SIDES = {"d6": 6, "d10": 10}


class PlayerMove(BaseModel):
    """One hero's answer to the game master's prompt."""

    move: str = Field(
        ...,
        description="What your hero does or says, in the first person, one or two "
        "sentences; on a dice check, the number you rolled; on a party choice, one "
        "option exactly as written",
    )


async def decide_move(
    hero: Character,
    party: list[Character],
    prompt: PromptType,
    scenes: list[Scene],
    actions: list[str],
    setting: str,
    story_map: str,
) -> str:
    """The hero's move, in the form a human player would enter it."""
    rolls: list[int] = []

    def look_at_story_map() -> str:
        """The places the party has reached, the people it has met, and the clues
        and truths it has found. Use it to recall leads before deciding."""
        return story_map

    def read_party_sheets() -> str:
        """Every hero's character sheet: stats, health, skills and inventory."""
        return "\n\n".join(character_sheet(c) for c in party)

    tools: list[Callable[[], object]] = [look_at_story_map, read_party_sheets]
    die = prompt.dice_type or "d10"
    if prompt.type == "dice_check":

        def roll_dice() -> int:
            """Roll your die for this check. The result is final."""
            rolls.append(random.randint(1, DIE_SIDES[die]))
            return rolls[-1]

        tools.append(roll_dice)

    agent = text_agent(PlayerMove, tools)
    result = await call_with_retries(
        agent.run,
        build_player_prompt(
            hero_name=hero.name,
            sheet=character_sheet(hero),
            setting=setting,
            story=story_so_far(scenes, actions),
            prompt=prompt,
        ),
    )
    move = result.output.move.strip()

    if prompt.type == "dice_check":
        if not rolls:  # it never rolled: the game rolls for it
            rolls.append(random.randint(1, DIE_SIDES[die]))
            logger.warning(f"{hero.name} didn't roll; the game rolled {rolls[0]}")
        # A run asked again after a failure rolls again: the first die counts.
        move = str(rolls[0])
    elif prompt.type == "party_choice" and prompt.options:
        move = _closest_option(move, prompt.options)
    elif prompt.type == "dialogue":
        move = move.strip('"“”')
    game_log.record(f"AI companion {hero.name}", {"move": move, "rolls": rolls})
    return move


def character_sheet(hero: Character) -> str:
    return (
        f"{hero.name}"
        + (f", {hero.archetype}" if hero.archetype else "")
        + f"\n- Health: {hero.current_health}/{hero.maximum_health}"
        + f"\n- Strength {hero.strength}, Intelligence {hero.intelligence}, "
        f"Agility {hero.agility}"
        + f"\n- Personality: {hero.personality}"
        + f"\n- Backstory: {hero.backstory}"
        + f"\n- Skills: {', '.join(hero.skills) or 'none'}"
        + f"\n- Inventory: {format_inventory(hero.inventory)}"
    )


def story_so_far(scenes: list[Scene], actions: list[str]) -> str:
    """The scenes as the players read them, with what the party answered."""
    parts = []
    in_full_from = len(scenes) - SCENES_IN_FULL
    for i, scene in enumerate(scenes):
        if i < in_full_from and scene.summary:
            part = f"Scene {scene.id} (in short): {scene.summary}"
        else:
            part = f"Scene {scene.id}:\n{scene.text}"
        if i < len(actions):
            part += f"\nThe party answered: {actions[i]}"
        parts.append(part)
    return "\n\n".join(parts)


def _closest_option(move: str, options: list[str]) -> str:
    """The option the agent picked, matched leniently; the first one otherwise."""
    said = move.lower().strip(' ."')
    for option in options:
        if option.lower().strip(" .") == said or option.lower() in said:
            return option
    logger.warning(f"No option matches {move!r}; taking {options[0]!r}")
    return options[0]
