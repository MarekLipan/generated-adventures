#!/usr/bin/env python3
"""Local image-generation inference service.

Loads the local image backend (FLUX.2 Klein) ONCE at startup,
keeps it warm in GPU memory, and serves generation over HTTP. The game (or any
device on the same LAN) becomes a thin client via IMAGE_PROVIDER="http".

Run it:
    uv run adventures-image-server

Key design points for a single-GPU box:
  * ONE model instance, ONE worker. Never run with multiple uvicorn workers — each
    would load its own copy of the model and fight over the GPU.
  * A global lock serializes generation: the GPU can only do one image at a time,
    so concurrent requests queue rather than overlap (which would OOM/crash).
  * Startup warmup runs one throwaway generation so the first real request doesn't
    pay the one-time quantization / CUDA-autotune cost.

LAN access: IMAGE_SERVER_HOST defaults to 0.0.0.0 (all interfaces). Point a client
at http://<this-machine-ip>:<port>. See docs/image-server.md for finding your
address and opening the Windows firewall port.
"""

import asyncio
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import TypeAdapter

from generated_adventures.core import game_log
from generated_adventures.core.config import settings
from generated_adventures.core.image_backends import (
    SceneSubject,
    _local_backend_for_server,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
game_log.setup_app_log()
logger = logging.getLogger("image_server")

# The scene endpoint's `subjects` form field: a JSON list of SceneSubject.
SUBJECT_LIST = TypeAdapter(list[SceneSubject])

# Holds the warm model and the lock that serializes GPU access.
STATE: dict = {"generator": None, "lock": None}


def _check_api_key(x_api_key: str | None) -> None:
    """Enforce the shared secret if one is configured."""
    expected = settings.IMAGE_SERVER_API_KEY
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading image backend (this may take ~30-60s)...")
    generator = _local_backend_for_server()
    STATE["generator"] = generator
    STATE["lock"] = asyncio.Lock()

    # Warmup: trigger quantization / kernel autotune so request #1 is fast.
    try:
        logger.info("Warming up with a throwaway generation...")
        with tempfile.TemporaryDirectory() as td:
            await asyncio.to_thread(
                generator.generate_character_image,
                "a small grey stone, plain background",
                Path(td) / "warmup.png",
            )
        logger.info("✓ Warmup complete — server ready")
    except Exception as e:  # non-fatal: serve anyway, first request just pays the cost
        logger.warning(f"Warmup failed ({e}); serving without warmup")

    yield
    STATE.clear()


app = FastAPI(title="Generated Adventures Image Server", lifespan=lifespan)


@app.get("/health")
async def health():
    gen = STATE.get("generator")
    return {
        "status": "ready" if gen is not None else "loading",
        "backend": type(gen).__name__ if gen else None,
        "provider": settings.IMAGE_PROVIDER,
    }


async def _run_generation(call) -> bytes:
    """Serialize GPU access, run a blocking `call(out_path)` in a thread, return PNG bytes.

    `call` is a closure that takes the output Path and invokes the backend with the
    right arguments, returning the saved path (or None on failure).
    """
    gen = STATE.get("generator")
    lock = STATE.get("lock")
    if gen is None or lock is None:
        raise HTTPException(status_code=503, detail="Model still loading")

    async with lock:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.png"
            result = await asyncio.to_thread(call, out)
            if result is None or not out.exists():
                raise HTTPException(status_code=500, detail="Generation failed")
            return out.read_bytes()


@app.post("/generate/character")
async def generate_character(
    prompt: str = Form(...),
    art_style: str | None = Form(default=None),
    photo: UploadFile | None = File(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(x_api_key)
    gen = STATE["generator"]

    # An optional profile photo drives the hero's likeness; persist it so the
    # backend (which takes file paths) can use it as a reference.
    with tempfile.TemporaryDirectory() as td:
        refs: list[Path] | None = None
        if photo is not None:
            data = await photo.read()
            if data:
                p = Path(td) / f"photo_{Path(photo.filename or 'photo').name}"
                p.write_bytes(data)
                refs = [p]

        png = await _run_generation(
            lambda out: gen.generate_character_image(
                prompt, out, reference_images=refs, art_style=art_style
            )
        )
    return Response(content=png, media_type="image/png")


@app.post("/generate/scene")
async def generate_scene(
    prompt: str = Form(...),
    art_style: str | None = Form(default=None),
    references: list[UploadFile] = File(default=[]),
    subjects: str = Form(default=""),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(x_api_key)
    gen = STATE["generator"]
    try:
        framed = SUBJECT_LIST.validate_json(subjects) if subjects else []
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Bad subjects: {e}") from e

    # Persist uploaded reference images to a temp dir; the backend takes file paths.
    # An empty upload is skipped, so subjects' reference indexes are renumbered.
    with tempfile.TemporaryDirectory() as td:
        ref_paths: list[Path] = []
        kept_index: dict[int, int] = {}
        for i, uf in enumerate(references or []):
            data = await uf.read()
            if not data:
                continue
            p = Path(td) / f"ref_{i}_{Path(uf.filename or 'ref').name}"
            p.write_bytes(data)
            kept_index[i] = len(ref_paths)
            ref_paths.append(p)
        framed = [
            s.model_copy(update={"reference": kept_index.get(s.reference)})
            if s.reference is not None
            else s
            for s in framed
        ]

        png = await _run_generation(
            lambda out: gen.generate_scene_image(
                prompt,
                out,
                reference_images=ref_paths or None,
                art_style=art_style,
                subjects=framed or None,
            )
        )
    return Response(content=png, media_type="image/png")


def main():
    import uvicorn

    logger.info(
        f"Starting image server on {settings.IMAGE_SERVER_HOST}:{settings.IMAGE_SERVER_PORT} "
        f"(hosting provider '{settings.IMAGE_PROVIDER}')"
    )
    # workers=1 is critical: a single model instance owns the GPU.
    uvicorn.run(
        app,
        host=settings.IMAGE_SERVER_HOST,
        port=settings.IMAGE_SERVER_PORT,
        workers=1,
    )


if __name__ == "__main__":
    main()
