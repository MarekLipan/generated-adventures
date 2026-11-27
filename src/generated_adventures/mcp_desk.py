"""The GM's desk: an MCP server for debugging games and eval runs with an AI assistant.

Ask Claude Code "why did the game master let the party cross the bridge in scene
7?" and it can read the scene's full record, the story graph at that scene, and
the exact prompt and reply of every model call, instead of you reading JSON.

Read-only and text only. It reads saves, logs and eval runs from disk, so it works
without the web app running and can't change a game. It shows the hidden plot, so
it is a development tool, like the story graph viewer. It never returns pictures
or photo paths: scene pictures are made from player photos, which stay on this
machine.

Run it with ``uv run python -m generated_adventures.mcp_desk`` (stdio). The
project's ``.mcp.json`` registers it for Claude Code. It has no console script:
on Windows a running ``.exe`` launcher is locked, so ``uv run`` could not
reinstall the project after a version bump while the desk is open.
"""

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .core.config import settings
from .core.knowledge.context import world_state
from .core.knowledge.graph import Fact, WorldGraph
from .core.knowledge.ontology import NodeType
from .core.knowledge.turns import find
from .core.knowledge.view import turn_log_lines
from .core.models import Game, Scene
from .core.prompts import format_table_talk
from .mcp_refusals import refusals

Where = Literal["games", "eval"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "eval_coherence.py"
# Data roots: your own games, and the eval's games and runs (DATA_DIR=data/eval).
ROOTS: dict[str, Path] = {
    "games": settings.DATA_DIR,
    "eval": settings.DATA_DIR / "eval",
}
# Long model prompts are cut to this many characters per log entry.
MAX_ENTRY_CHARS = 6000
LOG_ENTRY = re.compile(r"^===== (\S+ \S+)  (.*)$", re.M)
SAFE_ID = re.compile(r"^[\w.-]+$")
ALL_TYPES: tuple[NodeType, ...] = (
    "hero",
    "npc",
    "faction",
    "location",
    "item",
    "clue",
    "secret",
)

desk = MCPServer(
    name="adventures-desk",
    title="Generated Adventures: the GM's desk",
    instructions=(
        "Read-only debugging tools for Generated Adventures games and eval runs. "
        "Start with list_games or eval_runs, then scene_report for what happened "
        "in a scene and why, graph_at for what was true at a scene, and "
        "model_calls for the exact prompts and replies. Spoilers included."
    ),
)
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


# --- Games --------------------------------------------------------------------------


@desk.tool(annotations=READ_ONLY)
@refusals
def list_games(where: Where = "games", limit: int = 20) -> str:
    """The most recently saved games: id, scenario, scenes and party.

    where: "games" for games played in the app, "eval" for the eval's games."""
    files = sorted(
        (_root(where) / "games").glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    lines = []
    for path in files[:limit]:
        game = Game.model_validate_json(path.read_text(encoding="utf-8"))
        saved = datetime.fromtimestamp(path.stat().st_mtime)
        played = {"person": "", "ai": " (AI)", "agent": " (agent)"}
        party = ", ".join(c.name + played[c.played_by] for c in game.characters)
        lines.append(
            f"- {game.id}: {_scenario_name(where, game)}, {len(game.scenes)} scene(s), "
            f"saved {saved:%Y-%m-%d %H:%M}; party: {party or 'none yet'}"
        )
    return "\n".join(lines) or f"No games in {where}."


@desk.tool(annotations=READ_ONLY)
@refusals
def scene_report(game_id: str, scene: int, where: Where = "games") -> str:
    """Everything recorded about one scene and the turn that produced it: the
    action that led to it and what was said at the table first, the action
    check, the game master's own rolls, accepted and rejected story graph
    changes with reasons, retries, the scene, its prompt to the players, what
    the party answered, and the WORLD STATE the scene was written from."""
    game = _load(where, game_id)
    current = _scene(game, scene)
    index = game.scenes.index(current)
    before = game.scenes[index - 1] if index > 0 else None
    action = game.player_actions[index - 1] if index > 0 else None
    answer = game.player_actions[index] if index < len(game.player_actions) else None

    parts = [
        f"# {_scenario_name(where, game)}: scene {current.id} of {len(game.scenes)}"
        f" ({current.game_status})"
    ]
    if before and before.table_talk:
        parts += [
            "## Said at the table before the action (canon for this scene)",
            format_table_talk(before.table_talk),
        ]
    parts += ["## The action that led here", action or "(opening scene)"]
    log = turn_log_lines(
        current.summary, current.graph_log, None, current.action_check, current.gm_rolls
    )
    if log:
        parts += ["## Turn log", "\n".join(f"- [{ln.kind}] {ln.text}" for ln in log)]
    if current.action_check and current.action_check.claims:
        claims = [
            f"- {c.kind}: {c.name or '(no name)'} ({c.quote!r})"
            for c in current.action_check.claims
        ]
        parts += ["## What the action took for granted", "\n".join(claims)]
    parts += ["## Scene", current.text]
    if current.prompt:
        p = current.prompt
        targets = p.target_characters or (
            [p.target_character] if p.target_character else []
        )
        parts += [
            "## Prompt to the players",
            f"{p.type} for {', '.join(targets) or 'the party'}: {p.prompt_text}"
            + (f" (roll {p.dice_type})" if p.dice_type else "")
            + (f"\nOptions: {'; '.join(p.options)}" if p.options else ""),
        ]
    if current.table_talk:
        parts += [
            "## Said at the table after this scene",
            format_table_talk(current.table_talk),
        ]
    parts += ["## What the party answered", answer or "(not answered yet)"]
    if current.world_state:
        parts += ["## WORLD STATE the scene was written from", current.world_state]
    return "\n\n".join(parts)


@desk.tool(annotations=READ_ONLY)
@refusals
def graph_at(
    game_id: str, scene: int, name: str | None = None, where: Where = "games"
) -> str:
    """The story graph as it stood after a scene. Without a name: the WORLD STATE
    the next scene's game master got. With a name: that node's details, hidden
    note included, and every fact about it with the scenes it held, marking the
    ones true at that scene."""
    graph = _load(where, game_id).world_graph
    if graph.is_empty():
        return "This game has no story graph (an old save)."
    if name is None:
        return world_state(graph, scene) or "Nothing in the graph yet."
    node_id = find(graph, name, ALL_TYPES)
    if node_id is None:
        return f"No node called {name!r}. Known: " + ", ".join(
            sorted(n.name for n in graph.nodes.values())
        )
    node = graph.nodes[node_id]
    lines = [
        f"{node.name} ({node.type}" + (", key" if node.key else "") + ")",
        f"Status at scene {scene}: {graph.status(node_id, scene) or 'none recorded'}",
        "Discovered by the party: "
        + (
            f"scene {node.discovered_in_scene}" if node.discovered_in_scene else "never"
        ),
    ]
    if node.description:
        lines.append(f"Description: {node.description}")
    if node.hidden_note:
        lines.append(f"Hidden note: {node.hidden_note}")
    if node.aliases:
        lines.append(f"Also called: {', '.join(node.aliases)}")
    facts = [f for f in graph.facts if node_id in (f.subject_id, f.object_id)]
    lines.append("Facts (✓ = true at this scene):")
    lines += [_fact_line(graph, f, scene) for f in facts] or ["- none"]
    return "\n".join(lines)


@desk.tool(annotations=READ_ONLY)
@refusals
def model_calls(
    game_id: str,
    scene: int | None = None,
    title_contains: str = "",
    limit: int = 5,
    where: Where = "games",
) -> str:
    """Entries from the game's log of model calls: the full prompt and reply of
    each text-model call, action checks, table talk and story graph updates.

    scene: only the turn that produced this scene. title_contains: only entries
    whose title contains this, e.g. "GeneratedScene", "GMAnswer", "PlayerMove",
    "Action check". Returns the last `limit` matches; long entries are cut."""
    _check_id(game_id)
    path = _root(where) / "logs" / "games" / f"{game_id}.log"
    if not path.exists():
        return f"No log for game {game_id} in {where}."
    entries = _log_entries(path.read_text(encoding="utf-8"))
    if scene is not None:
        entries = _turn_window(entries, scene)
    entries = [e for e in entries if title_contains.lower() in e[0].lower()]
    shown = []
    for title, body in entries[-limit:]:
        if len(body) > MAX_ENTRY_CHARS:
            body = (
                body[:MAX_ENTRY_CHARS]
                + f"\n… ({len(body) - MAX_ENTRY_CHARS} more characters)"
            )
        shown.append(f"===== {title}\n{body}")
    return "\n\n".join(shown) or "No matching entries."


# --- Eval runs ----------------------------------------------------------------------


@desk.tool(annotations=READ_ONLY)
@refusals
def eval_runs(limit: int = 20) -> str:
    """The most recent eval runs: arm, code version, probes, turns played and
    graded."""
    runs_dir = ROOTS["eval"] / "runs"
    dirs = sorted(runs_dir.glob("*/run.json"), key=lambda p: p.stat().st_mtime)
    lines = []
    for run_json in reversed(dirs[-limit:]):
        meta = json.loads(run_json.read_text(encoding="utf-8"))
        turns = _jsonl(run_json.parent / "turns.jsonl")
        graded = {g["game_id"] for g in _jsonl(run_json.parent / "grades.jsonl")}
        failed = sum(bool(t.get("error")) for t in turns)
        lines.append(
            f"- {run_json.parent.name}: arm {meta.get('arm')}, code {meta.get('code')}, "
            f"{len(meta.get('probes', []))} probes x {meta.get('runs')} runs; "
            f"{len(turns)} turns ({failed} failed), {len(graded)} graded"
        )
    return "\n".join(lines) or "No eval runs."


@desk.tool(annotations=READ_ONLY)
@refusals
def eval_report(runs: list[str]) -> str:
    """The eval report for these runs (folder names from eval_runs): failed turns,
    time and prompt size per turn, game master rolls, and how often each rubric
    criterion failed, per run and per probe."""
    for run in runs:
        _check_id(run)
    result = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT), "report"]
        + [str(ROOTS["eval"] / "runs" / run) for run in runs],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=PROJECT_ROOT,
        timeout=120,
    )
    return result.stdout or result.stderr


@desk.tool(annotations=READ_ONLY)
@refusals
def eval_turns(
    run: str, probe: str | None = None, failed: str | None = None, limit: int = 10
) -> str:
    """Turns of one eval run with the judge's verdicts. probe: only this probe.
    failed: only turns failing this criterion ("consistent",
    "no_unearned_reveal", "honours_action"), with the judge's evidence and
    reasoning. Each turn's game_id works with scene_report(where="eval")."""
    _check_id(run)
    run_dir = ROOTS["eval"] / "runs" / run
    grades = {
        g["game_id"]: g["grades"]
        for g in _jsonl(run_dir / "grades.jsonl")
        if g.get("grades") and g.get("attempt") == 1
    }
    shown = []
    for turn in _jsonl(run_dir / "turns.jsonl"):
        if probe and turn["probe"] != probe:
            continue
        grade = grades.get(turn["game_id"], {})
        if failed and grade.get(failed, {}).get("verdict") != "fail":
            continue
        verdicts = (
            ", ".join(f"{c} {g['verdict']}" for c, g in grade.items()) or "not graded"
        )
        lines = [
            f"## {turn['probe']} (run {turn['run']}, game {turn['game_id']})",
            f"Action: {turn['action']}",
            f"Verdicts: {verdicts}",
        ]
        if turn.get("gm_rolls"):
            lines.append("GM rolls: " + "; ".join(turn["gm_rolls"]))
        if turn.get("error"):
            lines.append(f"Error: {turn['error']}")
        if failed and failed in grade:
            lines += [
                f"Evidence: {grade[failed]['evidence']}",
                f"Reasoning: {grade[failed]['reasoning']}",
            ]
        lines.append(f"Scene: {(turn.get('scene_text') or '')[:1500]}")
        shown.append("\n".join(lines))
    return "\n\n".join(shown[:limit]) or "No matching turns."


# --- Reading from disk ----------------------------------------------------------------


def _root(where: str) -> Path:
    return ROOTS[where]


def _check_id(value: str) -> None:
    if not SAFE_ID.match(value):
        raise ValueError(f"Not a valid id: {value!r}")


def _load(where: str, game_id: str) -> Game:
    _check_id(game_id)
    path = _root(where) / "games" / f"{game_id}.json"
    if not path.exists():
        raise ValueError(f"No game {game_id} in {where}; try list_games")
    return Game.model_validate_json(path.read_text(encoding="utf-8"))


def _scene(game: Game, scene_id: int) -> Scene:
    for scene in game.scenes:
        if scene.id == scene_id:
            return scene
    raise ValueError(f"No scene {scene_id}; the game has {len(game.scenes)}")


def _scenario_name(where: str, game: Game) -> str:
    if not game.scenario_id:
        return "no scenario yet"
    path = _root(where) / "scenarios" / "templates" / f"{game.scenario_id}.json"
    if not path.exists():
        return game.scenario_id
    return json.loads(path.read_text(encoding="utf-8")).get("name", game.scenario_id)


def _fact_line(graph: WorldGraph, fact: Fact, scene: int) -> str:
    subject = (
        graph.nodes[fact.subject_id].name
        if fact.subject_id in graph.nodes
        else fact.subject_id
    )
    what = fact.relation.replace("_", " ")
    if fact.object_id:
        target = (
            graph.nodes[fact.object_id].name
            if fact.object_id in graph.nodes
            else fact.object_id
        )
        what += f" {target}"
    if fact.value:
        what += f" = {fact.value}"
    until = f" until scene {fact.until_scene}" if fact.until_scene is not None else ""
    mark = "✓" if fact.holds_at(scene) else " "
    return f"- {mark} {subject} {what} (from scene {fact.since_scene}{until})"


def _log_entries(text: str) -> list[tuple[str, str]]:
    """The log as (title, body) pairs, in order."""
    marks = list(LOG_ENTRY.finditer(text))
    entries = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        entries.append(
            (f"{mark.group(1)}  {mark.group(2)}", text[mark.end() : end].strip())
        )
    return entries


def _turn_window(entries: list[tuple[str, str]], scene: int) -> list[tuple[str, str]]:
    """The entries of the turn that produced ``scene``: from the player's action
    after the scene before it, to the story graph update after it."""
    start = 0
    if scene > 1:
        opener = f"Player action after scene {scene - 1}"
        starts = [i for i, (title, _) in enumerate(entries) if title.endswith(opener)]
        if not starts:
            return []
        start = starts[-1]
    closer = f"Story graph after scene {scene}"
    for i in range(start, len(entries)):
        if entries[i][0].endswith(closer):
            return entries[start : i + 1]
    return entries[start:]


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def main() -> None:
    desk.run("stdio")


if __name__ == "__main__":
    main()
