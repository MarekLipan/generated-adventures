"""Shot types: how a scene illustration is framed.

The scene writer (the LLM) picks one shot per scene and lists the figures in that
shot's slot order. Each slot has a box, where the figure stands and how big it is,
and a staging note ("seen from behind", "cut off by the frame edge") that is added
to the figure's action. The renderer gets those boxes, so the framing comes from
here rather than from boxes the LLM invents, which tend to line everyone up side
by side at the same size.

Boxes are [top, left, bottom, right] on a 0-1000 grid stretched over the
1024x768 scene, as FLUX 3 expects. A box may run off the frame edge (0 or 1000)
to crop a figure that is close to the camera.

To add a shot: add its name to ShotName and an entry to SHOTS. The writer's
prompt (prompts.py) lists SHOTS automatically.
"""

from dataclasses import dataclass
from typing import Literal

Box = tuple[int, int, int, int]

ShotName = Literal[
    "establishing",
    "looming_threat",
    "over_the_shoulder",
    "clash",
    "close_up",
    "lone_figure",
    "group",
    "discovery",
    "custom",
]

# How many recent shots the writer is shown, to keep it from repeating one.
RECENT_SHOTS = 3


@dataclass(frozen=True)
class Slot:
    """One place in a shot: who goes there, where, and how they are staged."""

    role: str
    box: Box
    note: str = ""


@dataclass(frozen=True)
class Shot:
    """A framing the writer can choose."""

    when: str  # when to use it, for the writer
    camera: str  # the camera, for the image model
    slots: tuple[Slot, ...] = ()
    # Figures beyond the slots: this box, shifted sideways by `extra_step` each.
    extra: Box = (300, 40, 620, 150)
    extra_step: int = 120
    extra_note: str = "small, in the background"
    figures: str = ""  # what it suits, e.g. "2-3 figures", for the writer


# Keyed by ShotName (a test checks the two agree).
SHOTS: dict[str, Shot] = {
    "establishing": Shot(
        when="arriving somewhere new, or showing how big or strange a place is; "
        "the place is the subject",
        camera="Wide establishing shot; the setting fills the frame.",
        slots=(
            Slot(
                "the main figure",
                (640, 380, 900, 470),
                "small, in the lower part of the frame",
            ),
            Slot("a companion", (650, 480, 900, 560), "small, beside them"),
        ),
        extra=(650, 570, 900, 640),
        extra_step=80,
        extra_note="small, with the others",
        figures="0-4 small figures",
    ),
    "looming_threat": Shot(
        when="a confrontation where one side dominates: a foe blocks the way, a "
        "monster rises, a powerful figure intimidates",
        camera="Low-angle shot from near the ground, looking up at a towering figure.",
        slots=(
            Slot(
                "the threat",
                (0, 470, 1000, 1000),
                "towering in the near foreground, seen from below, cut off by the "
                "frame edge",
            ),
            Slot(
                "whoever faces it",
                (380, 60, 900, 320),
                "smaller, further back, facing the threat",
            ),
        ),
        extra=(430, 320, 820, 430),
        extra_step=-110,
        extra_note="small, behind the one facing the threat",
        figures="2-3 figures",
    ),
    "over_the_shoulder": Shot(
        when="a conversation, a standoff, or someone looking at something; we see "
        "what the first figure sees",
        camera="Over-the-shoulder shot from just behind one character.",
        slots=(
            Slot(
                "the one we look over (usually a hero)",
                (330, 0, 1000, 400),
                "seen from behind, back and shoulder to the viewer, large in the "
                "lower left",
            ),
            Slot(
                "who or what they face",
                (200, 520, 820, 800),
                "facing the viewer in the midground",
            ),
        ),
        extra=(250, 800, 800, 960),
        extra_step=-280,
        extra_note="in the midground, facing the viewer",
        figures="2-3 figures",
    ),
    "clash": Shot(
        when="fights, chases, escapes and sudden action",
        camera="Dynamic action shot, tilted diagonal composition, bodies in motion.",
        slots=(
            Slot(
                "the one striking or leaping",
                (150, 30, 1000, 480),
                "mid-movement, lunging toward the centre",
            ),
            Slot(
                "the one struck, dodging or fleeing",
                (60, 520, 820, 970),
                "recoiling, off balance",
            ),
        ),
        extra=(380, 420, 900, 600),
        extra_note="caught up in the action between them",
        figures="1-3 figures",
    ),
    "close_up": Shot(
        when="an emotional moment, a reveal on someone's face, a quiet decision",
        camera="Close-up on one face, head and shoulders; the background soft and dark.",
        slots=(
            Slot(
                "the focus", (0, 200, 1000, 800), "head and shoulders filling the frame"
            ),
            Slot(
                "someone at the edge",
                (250, 820, 1000, 1000),
                "out of focus at the frame edge, partly cut off",
            ),
        ),
        extra=(250, 0, 1000, 180),
        extra_note="out of focus at the frame edge, partly cut off",
        figures="1-2 figures",
    ),
    "lone_figure": Shot(
        when="isolation, a journey, awe or dread: one figure against something vast",
        camera="Very wide shot from far away or high above.",
        slots=(
            Slot(
                "the lone figure", (620, 430, 860, 520), "tiny against the surroundings"
            ),
        ),
        extra=(630, 520, 860, 590),
        extra_step=70,
        extra_note="tiny, near the first figure",
        figures="one figure",
    ),
    "group": Shot(
        when="the party gathers, plans, rests or faces something together",
        camera="Medium shot with the characters staggered in depth, not in a line.",
        slots=(
            Slot(
                "whoever leads the moment",
                (180, 330, 1000, 660),
                "in front, nearest the camera",
            ),
            Slot(
                "a second figure",
                (100, 30, 860, 330),
                "behind on the left, turned toward the first",
            ),
            Slot("a third figure", (120, 680, 820, 960), "further back on the right"),
        ),
        extra=(150, 0, 700, 170),
        extra_step=830,
        extra_note="at the back, partly hidden",
        figures="2-5 figures",
    ),
    "discovery": Shot(
        when="finding or examining an important object, clue or detail",
        camera="Close view of the object, lit as the centre of attention.",
        slots=(
            Slot(
                "the object", (220, 250, 820, 720), "large in the centre of the frame"
            ),
            Slot(
                "whoever examines it",
                (150, 720, 1000, 1000),
                "at the frame edge, leaning in, partly cut off",
            ),
        ),
        extra=(150, 0, 1000, 240),
        extra_note="at the other frame edge, partly cut off",
        figures="the object plus 0-2 figures",
    ),
    "custom": Shot(
        when="none of the above fits; give every figure your own box",
        camera="",
    ),
}


def layout(shot: str | None, count: int) -> list[tuple[Box, str]] | None:
    """(box, staging note) for each of `count` figures, in the shot's slot order.

    None for "custom" or an unknown shot: the writer's own boxes are used then.
    """
    framing = SHOTS.get(shot or "")
    if framing is None or not framing.slots:
        return None
    placed = [(slot.box, slot.note) for slot in framing.slots[:count]]
    for k in range(count - len(placed)):
        top, left, bottom, right = framing.extra
        shift = k * framing.extra_step
        width = right - left
        left = max(0, min(1000 - width, left + shift))
        placed.append(((top, left, bottom, left + width), framing.extra_note))
    return placed


def camera(shot: str | None) -> str:
    """The camera line for the image model, or "" for custom/unknown shots."""
    framing = SHOTS.get(shot or "")
    return framing.camera if framing else ""


def shot_menu() -> str:
    """The shot types as the writer's prompt lists them."""
    lines = []
    for name, framing in SHOTS.items():
        line = f"  - {name}: {framing.when}."
        if framing.slots:
            order = "; ".join(f"{i}) {s.role}" for i, s in enumerate(framing.slots, 1))
            line += f" List image_subjects in this order: {order}; then anyone else."
        if framing.figures:
            line += f" Suits {framing.figures}."
        lines.append(line)
    return "\n".join(lines)


def recent_shots_note(shots: list[str | None]) -> str:
    """A reminder of the last few shots, so the writer picks a different one."""
    recent = [s for s in shots if s][-RECENT_SHOTS:]
    if not recent:
        return ""
    return (
        f"RECENT ILLUSTRATION SHOTS (oldest first): {', '.join(recent)}. Choose a "
        "different shot for this scene unless the story truly calls for the same one."
    )
