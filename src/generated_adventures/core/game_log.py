"""A complete, readable log of everything sent to and received from the models.

Each game gets `data/logs/games/<game_id>.log`. It records every text-model call
(the full prompt and the full reply), every image request (the prompt, the
reference images and the final prompts the image backend built from them), and the
players' actions, in order, so any scene can be traced back to what produced it.
Work done outside a game goes to `data/logs/no-game.log`.

The current game travels in a context variable: the service layer wraps each call
in `for_game(game_id)`, and `asyncio.to_thread` copies the context, so image
backends running in worker threads log to the right game without being passed its
id. The Python log of the whole process goes to `data/logs/app.log`.
"""

import json
import logging
import logging.handlers
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

from .config import settings

logger = logging.getLogger(__name__)

LOG_DIR = settings.DATA_DIR / "logs"
GAME_LOG_DIR = LOG_DIR / "games"
NO_GAME_LOG = LOG_DIR / "no-game.log"
APP_LOG = LOG_DIR / "app.log"

_current_game: ContextVar[str | None] = ContextVar("current_game", default=None)
# Scene images, voiceovers and text calls run concurrently; keep entries whole.
_write_lock = threading.Lock()


@contextmanager
def for_game(game_id: str | None) -> Iterator[None]:
    """Send everything logged inside this block to the given game's log."""
    token = _current_game.set(game_id)
    try:
        yield
    finally:
        _current_game.reset(token)


def current_game() -> str | None:
    return _current_game.get()


def game_log_path(game_id: str) -> Path:
    return GAME_LOG_DIR / f"{game_id}.log"


def record(title: str, sections: dict[str, object], game_id: str | None = None) -> None:
    """Append one entry: a timestamped title, then each section under its own header.

    Values that aren't strings are written as indented JSON. Logging never breaks
    the game: a failed write is reported in the app log and otherwise ignored.
    """
    game_id = game_id or _current_game.get()
    path = game_log_path(game_id) if game_id else NO_GAME_LOG
    lines = [f"===== {datetime.now():%Y-%m-%d %H:%M:%S}  {title}"]
    for name, value in sections.items():
        text = value if isinstance(value, str) else _to_json(value)
        lines += [f"----- {name}", text.rstrip()]
    entry = "\n".join(lines) + "\n\n"
    try:
        with _write_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(entry)
    except OSError as e:
        logger.warning(f"Could not write the game log {path}: {e}")


def setup_app_log() -> None:
    """Also write the process's Python log to data/logs/app.log (rotated at 10 MB)."""
    root = logging.getLogger()
    if any(getattr(h, "_game_app_log", False) for h in root.handlers):
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        APP_LOG, maxBytes=10_000_000, backupCount=5, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s:%(name)s:%(message)s")
    )
    handler._game_app_log = True  # type: ignore[attr-defined]
    root.addHandler(handler)


def _to_json(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def pretty(text: str) -> str:
    """Indent a JSON reply so it reads well in the log; other text is unchanged."""
    try:
        return _to_json(json.loads(text))
    except (ValueError, TypeError):
        return text
