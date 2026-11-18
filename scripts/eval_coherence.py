#!/usr/bin/env python3
"""Play the evaluation probes against the current game code (text only).

Each probe action is played from the fixture's scene 6 (scripts/eval_fixture.py),
so every generated turn is graded against the same known facts. Images are
skipped and narration is off. Saves, logs and results go to data/eval/, apart
from your own games; run the app with DATA_DIR=data/eval to open them.

    uv run python scripts/eval_coherence.py play --arm A             # 10 probes x 5
    uv run python scripts/eval_coherence.py play --arm A --runs 1 --probes dead_npc

Each call writes data/eval/runs/<arm>-<time>/turns.jsonl: one line per turn with
the action, the generated scene, its status, the time it took and the tokens used.
"""

import os

# Before the game modules read their settings: keep eval data apart, no narration.
os.environ["DATA_DIR"] = "data/eval"
os.environ["TTS_PROVIDER"] = "none"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

from eval_fixture import PROBES, Probe, build_fixture  # noqa: E402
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
from generated_adventures.core.image_backends import ImageGenerator  # noqa: E402

RUNS_DIR = settings.DATA_DIR / "runs"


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
        self.calls.append((usage.request_tokens or 0, usage.response_tokens or 0))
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


async def play_probe(probe: Probe, meter: TokenMeter) -> dict:
    """Play one probe from a fresh copy of the fixture; returns the turn record."""
    scenario, fixture = build_fixture()
    persistence.save_scenario_template(scenario)
    game.games[fixture.id] = fixture
    persistence.save_game(fixture)

    meter.calls.clear()
    started = time.monotonic()
    error = None
    scene = None
    try:
        with game_log.for_game(fixture.id):
            scene = await game.advance_scene(fixture.id, probe.action)
    except Exception as e:  # noqa: BLE001 - one failed turn must not stop the run
        error = f"{type(e).__name__}: {e}"
    took = time.monotonic() - started
    if scene is None and error is None:
        error = "no scene returned"

    return {
        "probe": probe.id,
        "game_id": fixture.id,
        "action": probe.action,
        "scene_text": scene.text if scene else None,
        "scene_chars": len(scene.text) if scene else 0,
        "dm_prompt": scene.prompt.prompt_text if scene and scene.prompt else None,
        "game_status": scene.game_status if scene else None,
        "seconds": round(took, 1),
        "requests": len(meter.calls),
        "prompt_tokens": meter.calls[-1][0] if meter.calls else None,
        "output_tokens": sum(out for _, out in meter.calls),
        "error": error,
    }


async def play(arm: str, runs: int, probes: list[Probe], pause: float) -> pathlib.Path:
    media._image_generator = NoImages()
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
            record = {"arm": arm, "run": run} | await play_probe(probe, meter)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    play_cmd = commands.add_parser("play", help="play the probes and save the turns")
    play_cmd.add_argument("--arm", required=True, help="arm label, e.g. A")
    play_cmd.add_argument("--runs", type=int, default=5, help="repeats per probe")
    play_cmd.add_argument(
        "--probes",
        help="comma-separated probe ids (default: all): "
        + ", ".join(p.id for p in PROBES),
    )
    play_cmd.add_argument(
        "--pause", type=float, default=4.0, help="seconds between turns"
    )
    args = parser.parse_args()

    probes = PROBES
    if args.probes:
        wanted = args.probes.split(",")
        unknown = set(wanted) - {p.id for p in PROBES}
        if unknown:
            parser.error(f"unknown probes: {', '.join(sorted(unknown))}")
        probes = [p for p in PROBES if p.id in wanted]

    turns = asyncio.run(play(args.arm, args.runs, probes, args.pause))
    print(f"\nturns: {turns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
