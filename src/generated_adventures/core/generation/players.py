"""AI companions: an agent plays one hero, as a player at the table would.

Its prompt holds what the players see every turn: the setting, the scenes so
far, what was said at the table, the party's character sheets and the party's
story map (only what the party has found, see core.knowledge.view). It never gets
the DM notes, WORLD STATE or anything the party hasn't found, so it plays without
knowing the plot.

On its move it may first use tools, where it decides whether to act and needs the
answer before it can choose: ask the game master a question (from a bank that
refills slowly), or talk to another hero. ``core.game`` builds those tools,
because they change the game. Replying to another hero is one answer with no
tools, so two agents can't talk in circles.

A dice check needs no model at all: the game asked for the roll, so there is
nothing to decide, and the game rolls the die.

Before the game, it chooses its hero from the archetypes left, as a person does.
"""

import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Tool
from pydantic_ai.usage import UsageLimits

from .. import game_log
from ..character_updates import format_inventory
from ..llm import call_with_retries, text_agent
from ..models import Character, GeneratedArchetype, PromptType, Scene
from ..prompts import (
    build_hero_choice_prompt,
    build_player_prompt,
    player_move_request,
    player_reply_request,
)

logger = logging.getLogger(__name__)

# Scenes the agent reads in full; earlier ones as their one-line summaries.
SCENES_IN_FULL = 3
DIE_SIDES = {"d6": 6, "d10": 10}
# Model requests in one move, tool calls included: a guard against loops.
MAX_REQUESTS_PER_MOVE = 6


class PlayerMove(BaseModel):
    """One hero's answer to the game master's prompt."""

    move: str = Field(
        ...,
        description="What your hero does or says, in the first person, one or two "
        "sentences; on a party choice, one option exactly as written",
    )


class PlayerReply(BaseModel):
    reply: str = Field(..., description="What your hero says back, out loud")


class HeroChoice(BaseModel):
    """The hero a player chooses to play; the game master writes it."""

    archetype: str = Field(..., description="The archetype's name, exactly as written")
    gender: Literal["male", "female", "nonbinary"]
    age: Literal["young", "adult", "middle-aged", "older"]


@dataclass
class Seat:
    """What one AI companion knows at the table: only what the players know."""

    hero: Character
    party: list[Character]
    scenes: list[Scene]
    actions: list[str]
    setting: str
    story_map: str

    def prompt(self, request: tuple[str, str], tools_note: str = "") -> str:
        return build_player_prompt(
            hero_name=self.hero.name,
            sheet=character_sheet(self.hero),
            companions="\n\n".join(
                character_sheet(c) for c in self.party if c is not self.hero
            ),
            setting=self.setting,
            story_map=self.story_map,
            story=story_so_far(self.scenes, self.actions),
            table_talk=self.scenes[-1].table_talk if self.scenes else [],
            request=request,
            tools_note=tools_note,
        )


async def decide_move(
    seat: Seat,
    prompt: PromptType,
    tools: Sequence[Tool] = (),
    tools_note: str = "",
) -> str:
    """The hero's move, in the form a human player would enter it."""
    hero = seat.hero
    if prompt.type == "dice_check":
        # Nothing to decide: the game asked for the roll, so the game rolls.
        move = str(random.randint(1, DIE_SIDES[prompt.dice_type or "d10"]))
        game_log.record(f"AI companion {hero.name}", {"rolled": move})
        return move

    agent = text_agent(PlayerMove, tools, role="player")
    result = await call_with_retries(
        agent.run,
        seat.prompt(player_move_request(hero.name, prompt), tools_note),
        usage_limits=UsageLimits(request_limit=MAX_REQUESTS_PER_MOVE),
    )
    move = result.output.move.strip()
    if prompt.type == "party_choice" and prompt.options:
        move = _closest_option(move, prompt.options)
    elif prompt.type == "dialogue":
        move = move.strip('"“”')
    game_log.record(f"AI companion {hero.name}", {"move": move})
    return move


async def reply(seat: Seat, speaker: str, message: str) -> str:
    """The hero answers another hero once, with no tools."""
    agent = text_agent(PlayerReply, role="player")
    result = await call_with_retries(
        agent.run, seat.prompt(player_reply_request(seat.hero.name, speaker, message))
    )
    return result.output.reply.strip()


async def choose_hero(
    setting: str, party: list[Character], archetypes: list[GeneratedArchetype]
) -> tuple[GeneratedArchetype, HeroChoice]:
    """The hero the AI player chooses from ``archetypes``, what is left."""
    agent = text_agent(HeroChoice, role="player")
    sheets = "\n\n".join(character_sheet(c) for c in party)
    result = await call_with_retries(
        agent.run, build_hero_choice_prompt(setting, sheets, archetypes)
    )
    choice = result.output
    name = _closest_option(choice.archetype, [a.name for a in archetypes])
    game_log.record("AI player", {"chose": name, "gender": choice.gender})
    return next(a for a in archetypes if a.name == name), choice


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
