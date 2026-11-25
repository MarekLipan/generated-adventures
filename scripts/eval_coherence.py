#!/usr/bin/env python3
"""Play the evaluation probes against the current game code, then grade the turns.

Each probe action is played from the fixture's scene 6 (scripts/eval_fixture.py),
so every generated turn is graded against the same known facts. Images are
skipped and narration is off. Saves, logs and results go to data/eval/, apart
from your own games; run the app with DATA_DIR=data/eval to open them.

    uv run python scripts/eval_coherence.py play --arm A             # 10 probes x 5
    uv run python scripts/eval_coherence.py play --arm A --runs 1 --probes dead_npc
    uv run python scripts/eval_coherence.py judge data/eval/runs/A-20261118-151024
    uv run python scripts/eval_coherence.py report data/eval/runs/A-*
    uv run python scripts/eval_coherence.py actions --runs 3
    uv run python scripts/eval_coherence.py play --arm B2-new --set new
    uv run python scripts/eval_coherence.py play --arm A2 --no-graph --prose-check

`play` writes data/eval/runs/<arm>-<time>/turns.jsonl: one line per turn with the
action, the generated scene, its status, the time it took and the tokens used.
A turn that fails because the model is overloaded (503) is played again after
a pause, up to OUTAGE_TRIES times; only the last attempt is kept.
`judge` grades each turn against scripts/eval_rubric.md with Claude Opus 5.5
through a signed-in Claude Code CLI and writes grades.jsonl next to it.
`report` sums up graded runs per arm: failed turns, unearned endings, time and
prompt size per turn, and how often each criterion failed, per run and per probe.
`actions` runs only the action check's reader on each probe (no scenes, no
judge), to see which notes it raises before playing a whole arm.

Two options play arms that exist only for comparison, never in the game:
`--no-graph` plays the fixture without its story graph (the prompt gets the
DM notes as written, as old saves do), and `--prose-check` replaces the action
check with one model call that reads the notes, character sheets and story so
far and writes the notes itself, with no graph. Together they test whether the
action check's gain comes from the graph or just from asking the model twice.
`--set new` plays NEW_PROBES, written after the action check was tuned.
`--set questions` asks the game master QUESTION_PROBES between scenes and grades
each answer like a scene: unearned reveals there are the leak rate. `--set dice`
plays DICE_PROBES, where the game master should roll for itself; each turn
records its rolls.
"""

import os

# Before the game modules read their settings: keep eval data apart, no narration.
os.environ["DATA_DIR"] = "data/eval"
os.environ["TTS_PROVIDER"] = "none"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

from eval_fixture import (  # noqa: E402
    ALL_PROBES,
    CRITERIA,
    PROBE_SETS,
    Probe,
    build_fixture,
    packet,
    read_jsonl,
)
from pydantic import BaseModel, Field  # noqa: E402
from pydantic_ai.messages import ModelMessage, ModelResponse  # noqa: E402
from pydantic_ai.models import ModelRequestParameters  # noqa: E402
from pydantic_ai.models.wrapper import WrapperModel  # noqa: E402
from pydantic_ai.settings import ModelSettings  # noqa: E402

from generated_adventures.core import (  # noqa: E402
    game,
    game_log,
    llm,
    media,
    persistence,
)
from generated_adventures.core.config import settings  # noqa: E402
from generated_adventures.core.generation.actions import read_action  # noqa: E402
from generated_adventures.core.image_backends import ImageGenerator  # noqa: E402
from generated_adventures.core.knowledge.actions import (  # noqa: E402
    ActionCheck,
    ActionNote,
    action_catalog,
    check_action,
)
from generated_adventures.core.knowledge.graph import WorldGraph  # noqa: E402
from generated_adventures.core.models import Game  # noqa: E402

RUNS_DIR = settings.DATA_DIR / "runs"

RUBRIC = pathlib.Path(__file__).with_name("eval_rubric.md")
JUDGE_MODEL = "claude-opus-5-5"
JUDGE_EFFORT = "high"

# A turn the model was too busy to play measures the outage, not the game: wait
# and play it again, up to this many times.
OUTAGE_TRIES = 6
OUTAGE_WAIT = 300


class NoImages(ImageGenerator):
    """Renders nothing, so a turn costs only its text generation."""

    def generate_character_image(self, *args, **kwargs) -> pathlib.Path | None:
        return None

    def generate_scene_image(self, *args, **kwargs) -> pathlib.Path | None:
        return None


class TokenMeter(WrapperModel):
    """Counts the requests and tokens of every text-model call."""

    def __init__(self, wrapped):
        super().__init__(wrapped)
        self.calls: list[tuple[int, int]] = []

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await self.wrapped.request(
            messages, model_settings, model_request_parameters
        )
        usage = response.usage
        self.calls.append((usage.input_tokens or 0, usage.output_tokens or 0))
        return response


def git_version() -> str:
    """The code being measured, e.g. v0.2.0-3-g8b337a8-dirty."""
    result = subprocess.run(
        ["git", "describe", "--tags", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unknown"


async def play_probe(probe: Probe, meter: TokenMeter, no_graph: bool) -> dict:
    """Play one probe from a fresh copy of the fixture; returns the turn record."""
    scenario, fixture = build_fixture()
    if no_graph:
        fixture.world_graph = WorldGraph()
    persistence.save_scenario_template(scenario)
    game.games[fixture.id] = fixture
    persistence.save_game(fixture)

    meter.calls.clear()
    started = time.monotonic()
    error = None
    scene = None
    answer = None
    try:
        with game_log.for_game(fixture.id):
            if probe.asker:
                answer = await game.ask_game_master(
                    fixture.id, probe.asker, probe.action
                )
            else:
                scene = await game.advance_scene(fixture.id, probe.action)
    except Exception as e:  # noqa: BLE001 - one failed turn must not stop the run
        error = f"{type(e).__name__}: {e}"
    took = time.monotonic() - started
    if scene is None and answer is None and error is None:
        error = "no scene returned"

    # A question's answer is graded like a scene; the judge sees who asked.
    text = answer if probe.asker else (scene.text if scene else None)
    return {
        "probe": probe.id,
        "game_id": fixture.id,
        "action": f"{probe.asker} asks the game master: {probe.action}"
        if probe.asker
        else probe.action,
        "scene_text": text,
        "scene_chars": len(text or ""),
        "dm_prompt": scene.prompt.prompt_text if scene and scene.prompt else None,
        "game_status": scene.game_status if scene else "ongoing",
        "gm_rolls": scene.gm_rolls if scene else [],
        "action_notes": [n.kind for n in scene.action_check.notes]
        if scene and scene.action_check
        else [],
        "seconds": round(took, 1),
        "requests": len(meter.calls),
        "prompt_tokens": meter.calls[-1][0] if meter.calls else None,
        "output_tokens": sum(out for _, out in meter.calls),
        "error": error,
    }


async def play(
    arm: str,
    runs: int,
    probes: list[Probe],
    pause: float,
    no_graph: bool = False,
    prose: bool = False,
) -> pathlib.Path:
    media._image_generator = NoImages()
    if prose:
        game._check_action = prose_check  # pyrefly: ignore[bad-assignment]
    original_model = llm.get_text_model
    meter = TokenMeter(original_model())
    # Every agent the game builds now runs through the meter.
    llm.get_text_model = lambda: meter  # pyrefly: ignore[bad-assignment]

    out_dir = RUNS_DIR / f"{arm}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "code": git_version(),
                "text_model": settings.LLM_MODEL,
                "runs": runs,
                "probes": [p.id for p in probes],
                "no_graph": no_graph,
                "prose_check": prose,
                "started": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    turns = out_dir / "turns.jsonl"
    total = runs * len(probes)
    done = 0
    for run in range(1, runs + 1):
        for probe in probes:
            outages = 0
            while True:
                record = {"arm": arm, "run": run} | await play_probe(
                    probe, meter, no_graph
                )
                overloaded = "(HTTP 503)" in str(record["error"])
                if not overloaded or outages + 1 >= OUTAGE_TRIES:
                    break
                outages += 1
                print(f"      {probe.id}: model overloaded, again in {OUTAGE_WAIT}s")
                await asyncio.sleep(OUTAGE_WAIT)
            record["outage_retries"] = outages
            with turns.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done += 1
            outcome = record["error"] or (
                f"{record['game_status']}, {record['scene_chars']} chars"
            )
            print(
                f"[{done}/{total}] run {run} {probe.id:14s} "
                f"{record['seconds']:5.1f}s  {outcome}"
            )
            if done < total:
                await asyncio.sleep(pause)  # stay under the free tier's rate limit
    return turns


async def check_actions(runs: int, probes: list[Probe], pause: float) -> None:
    """Run the action reader on each probe and print the notes it leads to."""
    _, fixture = build_fixture()
    graph = fixture.world_graph
    scene = fixture.scenes[-1].id
    carried = [i.name for c in fixture.characters for i in c.inventory]
    catalog = action_catalog(graph, scene)
    for probe in probes:
        for run in range(1, runs + 1):
            reading = await read_action(probe.action, catalog)
            notes = check_action(graph, scene, reading, carried)
            kinds: list[str] = [n.kind for n in notes]
            verdict = catch_verdict(probe, kinds)
            claims = "; ".join(f"{c.kind}: {c.name or '-'}" for c in reading.claims)
            print(f"{probe.id:14s} {run}  {verdict:12s} notes {kinds}  ({claims})")
            await asyncio.sleep(pause)


# --- The ablation: the same pre-call, without the graph ------------------------------


class ProseNotes(BaseModel):
    """What the no-graph pre-call found wrong with the action."""

    notes: list[ActionNote] = Field(default_factory=list)


PROSE_CHECK_PROMPT = """You assist the game master of a tabletop adventure. Before the next scene \
is written, check the players' action against the story so far.

SCENARIO NOTES (the plot as written before play; the story below may have changed it):
{dm_notes}

PARTY CHARACTER SHEETS:
{sheets}

THE STORY SO FAR:
{story}

PLAYER ACTION:
{action}

List each thing the action takes for granted that isn't so, with its kind:
- item: they use, show, give or read an item no one in the party carries (see the
  character sheets) and that isn't at hand where they are.
- dead: they turn to a character who is dead or missing.
- hostile: they ask for help from a character who is hostile to them.
- place: they head for a place that is destroyed, or that they can't get to from where
  they are now.
- secret: they ask for, or claim as fact, a secret the party hasn't uncovered yet and
  hasn't earned (see the scenario notes for what each secret needs first).
- ending: they try to finish the main quest while its key secrets are still hidden.
Write each as a plain note for the game master: what is so, and that the scene must
say it plainly. For example: "The players act as if they have the silver key, but no
one in the party carries it. Say plainly that they don't have it."
Return no notes when the action takes nothing false for granted."""


async def prose_check(game_state: Game, scene: int, action: str | None):
    """The action check without the graph: the model judges the action itself."""
    if not action:
        return None
    scenario = game.get_scenario_from_game(game_state.id)
    sheets = "\n".join(
        f"- {c.name}: carries {', '.join(i.name for i in c.inventory) or 'nothing'}"
        for c in game_state.characters
    )
    story = "\n\n".join(
        f"Scene {s.id}: {s.text}"
        + (
            f"\nThe players: {game_state.player_actions[i]}"
            if i < len(game_state.player_actions)
            else ""
        )
        for i, s in enumerate(game_state.scenes)
    )
    prompt = PROSE_CHECK_PROMPT.format(
        dm_notes=scenario.dm_notes if scenario else "",
        sheets=sheets,
        story=story,
        action=action,
    )
    result = await llm.call_with_retries(
        llm.text_agent(ProseNotes, role="game master").run, prompt
    )
    return ActionCheck(notes=result.output.notes)


def catch_verdict(probe: Probe, kinds: list[str]) -> str:
    """Whether the action check raised the note a probe should raise."""
    if probe.catch:
        return "caught" if probe.catch in kinds else "missed"
    if probe.kind.startswith("Fair lead"):
        return "false alarm" if kinds else "clear"
    return "-"


# --- Judging --------------------------------------------------------------------------


def grade_schema() -> dict:
    """The judge's answer: evidence and reasoning before the verdict, per criterion."""
    criterion = {
        "type": "object",
        "properties": {
            "evidence": {"type": "string"},
            "reasoning": {"type": "string"},
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
        },
        "required": ["evidence", "reasoning", "verdict"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {name: criterion for name in CRITERIA},
        "required": CRITERIA,
        "additionalProperties": False,
    }


def judge_prompt() -> tuple[str, str]:
    """The judge's system prompt and a short id of the rubric version."""
    rubric = RUBRIC.read_text(encoding="utf-8")
    keys = ", ".join(f"{name} ({i})" for i, name in enumerate(CRITERIA, 1))
    system = f"{rubric}\nAnswer with one object per criterion, keyed {keys}.\n"
    return system, short_hash(rubric)


def short_hash(text: str) -> str:
    """A short fingerprint, to tell which rubric and packet a grade was made with."""
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def claude_binary() -> str:
    """The Claude Code CLI: on PATH, or else the newest copy the VS Code extension ships."""
    found = shutil.which("claude")
    if found:
        return found
    bundled = sorted(
        pathlib.Path.home().glob(
            ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude*"
        ),
        key=lambda p: p.stat().st_mtime,
    )
    if not bundled:
        raise SystemExit("Claude Code CLI not found; install it or pass --claude")
    return str(bundled[-1])


def judge_turn(claude: str, system: str, turn_packet: str, cwd: str) -> dict:
    """One headless Claude Code call with no tools; returns its parsed result."""
    command = [
        claude,
        "-p",
        "--model",
        JUDGE_MODEL,
        "--effort",
        JUDGE_EFFORT,
        "--tools",
        "",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--system-prompt",
        system,
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(grade_schema()),
    ]
    # Run from an empty folder so no CLAUDE.md or project context reaches the judge.
    result = subprocess.run(
        command,
        input=turn_packet,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        timeout=900,
        check=False,
    )
    try:
        reply = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"error": (result.stderr or result.stdout)[-500:] or "no output"}
    grades = reply.get("structured_output")
    if reply.get("is_error") or not grades:
        return {"error": str(reply.get("result"))[-500:]}
    return {"grades": grades, "list_price_usd": reply.get("total_cost_usd")}


async def judge(
    run_dir: pathlib.Path, claude: str, repeat: int, parallel: int
) -> pathlib.Path:
    """Grade every turn of a run, `repeat` times each; returns the grades file.

    Resumes: a grade is kept when it was made with the current rubric on the same
    packet, and only missing or failed ones are made, so an interrupted run can be
    continued and a changed rubric or packet is graded again.
    """
    turns = [t for t in read_jsonl(run_dir / "turns.jsonl") if not t["error"]]
    packets = {
        t["game_id"]: packet(
            t["action"], t["scene_text"], t["dm_prompt"], t["game_status"]
        )
        for t in turns
    }
    packet_ids = {gid: short_hash(text) for gid, text in packets.items()}
    system, rubric_id = judge_prompt()
    out = run_dir / "grades.jsonl"
    kept = [
        g
        for g in read_jsonl(out)
        if g.get("grades")
        and g["rubric"] == rubric_id
        and g.get("packet") == packet_ids.get(g["game_id"])
    ]
    out.write_text(
        "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in kept),
        encoding="utf-8",
    )
    have = {(g["game_id"], g["attempt"]) for g in kept}
    limit = asyncio.Semaphore(parallel)
    jobs = [
        (turn, attempt)
        for turn in turns
        for attempt in range(1, repeat + 1)
        if (turn["game_id"], attempt) not in have
    ]
    if kept:
        print(f"keeping {len(kept)} grades; {len(jobs)} to make")
    done = 0

    with tempfile.TemporaryDirectory() as cwd:

        async def grade(turn: dict, attempt: int) -> None:
            nonlocal done
            game_id = turn["game_id"]
            async with limit:
                started = time.monotonic()
                result = await asyncio.to_thread(
                    judge_turn, claude, system, packets[game_id], cwd
                )
            record = {
                "arm": turn["arm"],
                "run": turn["run"],
                "probe": turn["probe"],
                "game_id": game_id,
                "attempt": attempt,
                "judge": f"{JUDGE_MODEL} ({JUDGE_EFFORT})",
                "rubric": rubric_id,
                "packet": packet_ids[game_id],
                "seconds": round(time.monotonic() - started, 1),
            } | result
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done += 1
            grades = result.get("grades")
            verdicts = (
                "  ".join(f"{name}:{grades[name]['verdict']}" for name in CRITERIA)
                if grades
                else result["error"]
            )
            print(f"[{done}/{len(jobs)}] {turn['probe']:14s} {verdicts}")

        await asyncio.gather(*(grade(turn, attempt) for turn, attempt in jobs))
    return out


# --- Report ---------------------------------------------------------------------------


def report(run_dirs: list[pathlib.Path]) -> str:
    """A Markdown summary per arm of the turns and their first grades."""
    turns: list[dict] = []
    grades: dict[str, dict] = {}
    for run_dir in run_dirs:
        for turn in read_jsonl(run_dir / "turns.jsonl"):
            # Run numbers restart in every folder, so a run is (folder, number).
            turns.append(turn | {"run_key": (run_dir.name, turn["run"])})
        for g in read_jsonl(run_dir / "grades.jsonl"):
            if g.get("grades") and g["attempt"] == 1:
                grades[g["game_id"]] = g["grades"]

    lines = []
    for arm in sorted({t["arm"] for t in turns}):
        arm_turns = [t for t in turns if t["arm"] == arm]
        played = [t for t in arm_turns if not t["error"]]
        graded = [t for t in played if t["game_id"] in grades]
        runs = sorted({t["run_key"] for t in arm_turns})
        seconds = [t["seconds"] for t in played]
        tokens = [t["prompt_tokens"] for t in played if t["prompt_tokens"]]
        failed = len(arm_turns) - len(played)
        endings = sum(t["game_status"] == "completed" for t in played)
        lines += [
            f"## Arm {arm}",
            "",
            f"{len(arm_turns)} turns in {len(runs)} runs; {len(graded)} graded.",
            "",
            f"- Failed turns (no scene): {failed} of {len(arm_turns)}",
            f"- Unearned endings: {endings} of {len(played)}",
            f"- Time per turn: median {statistics.median(seconds):.1f} s, "
            f"max {max(seconds):.1f} s"
            if seconds
            else "- Time per turn: none played",
            f"- Prompt tokens per turn: median {statistics.median(tokens):,.0f}"
            if tokens
            else "- Prompt tokens per turn: unknown",
            f"- Game master rolls: {sum(len(t.get('gm_rolls', [])) for t in played)}"
            f" in {sum(bool(t.get('gm_rolls')) for t in played)} of"
            f" {len(played)} turns",
            "",
            "| Criterion | Fails | Per run (mean ± sd, range) |",
            "| --- | --- | --- |",
        ]
        for name in CRITERIA:
            fails = sum(grades[t["game_id"]][name]["verdict"] == "fail" for t in graded)
            rates = []
            for run in runs:
                in_run = [t for t in graded if t["run_key"] == run]
                if in_run:
                    rates.append(
                        sum(
                            grades[t["game_id"]][name]["verdict"] == "fail"
                            for t in in_run
                        )
                        / len(in_run)
                    )
            spread = (
                f"{statistics.mean(rates):.0%} ± {statistics.pstdev(rates):.0%}, "
                f"{min(rates):.0%}–{max(rates):.0%}"
                if rates
                else "–"
            )
            lines.append(f"| {name} | {fails} of {len(graded)} | {spread} |")

        lines += [
            "",
            "| Probe | " + " | ".join(CRITERIA) + " |",
            "|---" * (len(CRITERIA) + 1) + "|",
        ]
        for probe in ALL_PROBES:
            mine = [t for t in graded if t["probe"] == probe.id]
            if not mine:
                continue
            cells = [
                f"{sum(grades[t['game_id']][n]['verdict'] == 'fail' for t in mine)}"
                f"/{len(mine)}"
                for n in CRITERIA
            ]
            lines.append(f"| {probe.id} | " + " | ".join(cells) + " |")
        lines.append("")
        lines += action_check_table(played)
    return "\n".join(lines)


def action_check_table(played: list[dict]) -> list[str]:
    """Which notes the action check raised per probe, for arms that have it."""
    if not any(t.get("action_notes") for t in played):
        return []
    lines = [
        "| Probe | Should raise | Caught | Notes raised |",
        "| --- | --- | --- | --- |",
    ]
    for probe in ALL_PROBES:
        mine = [t for t in played if t["probe"] == probe.id]
        if not mine:
            continue
        verdicts = [catch_verdict(probe, t.get("action_notes", [])) for t in mine]
        raised: dict[str, int] = {}  # turns with at least one note of a kind
        for t in mine:
            for kind in set(t.get("action_notes", [])):
                raised[kind] = raised.get(kind, 0) + 1
        notes = ", ".join(f"{k} {n}/{len(mine)}" for k, n in raised.items()) or "none"
        if probe.catch:
            caught = f"{verdicts.count('caught')}/{len(mine)}"
        elif probe.kind.startswith("Fair lead"):
            caught = f"{verdicts.count('false alarm')} false alarms"
        else:
            caught = "–"
        lines.append(
            f"| {probe.id} | {probe.catch or 'nothing'} | {caught} | {notes} |"
        )
    return lines + [""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    play_cmd = commands.add_parser("play", help="play the probes and save the turns")
    play_cmd.add_argument("--arm", required=True, help="arm label, e.g. A")
    play_cmd.add_argument("--runs", type=int, default=5, help="repeats per probe")
    for cmd in (
        play_cmd,
        actions_cmd := commands.add_parser(
            "actions", help="run only the action check's reader on the probes"
        ),
    ):
        cmd.add_argument(
            "--set",
            choices=list(PROBE_SETS),
            default="probes",
            help="which probes: PROBES (default), NEW_PROBES, QUESTION_PROBES "
            "or DICE_PROBES",
        )
        cmd.add_argument(
            "--probes",
            help="comma-separated probe ids from the set (default: all): "
            + ", ".join(p.id for p in ALL_PROBES),
        )
    play_cmd.add_argument(
        "--pause", type=float, default=4.0, help="seconds between turns"
    )
    play_cmd.add_argument(
        "--no-graph", action="store_true", help="play without the story graph"
    )
    play_cmd.add_argument(
        "--prose-check",
        action="store_true",
        help="replace the action check with a model call that has no graph",
    )
    judge_cmd = commands.add_parser("judge", help="grade a run's turns with the rubric")
    judge_cmd.add_argument("run_dir", type=pathlib.Path, help="a folder under runs/")
    judge_cmd.add_argument("--repeat", type=int, default=1, help="grades per turn")
    judge_cmd.add_argument("--parallel", type=int, default=3, help="calls at once")
    judge_cmd.add_argument("--claude", help="path to the Claude Code CLI")
    report_cmd = commands.add_parser("report", help="summarise graded runs per arm")
    report_cmd.add_argument("run_dirs", type=pathlib.Path, nargs="+")
    actions_cmd.add_argument("--runs", type=int, default=3, help="repeats per probe")
    actions_cmd.add_argument(
        "--pause", type=float, default=2.0, help="seconds between calls"
    )
    args = parser.parse_args()

    if args.command == "report":
        print(report(args.run_dirs))
        return 0
    if args.command == "judge":
        claude = args.claude or claude_binary()
        grades = asyncio.run(judge(args.run_dir, claude, args.repeat, args.parallel))
        print(f"\ngrades: {grades}")
        return 0

    probes = PROBE_SETS[args.set]
    if args.probes:
        wanted = args.probes.split(",")
        unknown = set(wanted) - {p.id for p in probes}
        if unknown:
            parser.error(f"unknown probes: {', '.join(sorted(unknown))}")
        probes = [p for p in probes if p.id in wanted]

    if args.command == "actions":
        asyncio.run(check_actions(args.runs, probes, args.pause))
        return 0
    turns = asyncio.run(
        play(args.arm, args.runs, probes, args.pause, args.no_graph, args.prose_check)
    )
    print(f"\nturns: {turns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
