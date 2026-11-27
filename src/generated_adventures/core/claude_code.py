"""Claude, summoned by the game: one run of Claude Code for one piece of work.

A run is headless Claude Code (``claude -p``) at one role's MCP server: it does
the work it's given through that server's tools and stops. Nothing runs between
pieces of work. The guardrails, so a run learns only what its role may know:

- No built-in tools (``--tools ""``): no files, shell, web or subagents, so it
  can't read the saves, logs or scenario files, which hold the plot, or add
  itself another server.
- Only its role's MCP server (``--strict-mcp-config``), and only that server's
  tools are allowed (``--permission-mode dontAsk`` refuses anything else).
- It runs in its own folder outside the project (FOLDERS), so it loads none of
  the project's CLAUDE.md, memory or settings.

Claude Code keeps each run's conversation, so a later run can resume it. It
signs in as you do when you run ``claude`` yourself.
"""

import asyncio
import json
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import game_log

FOLDERS = Path.home() / ".generated-adventures" / "agents"
# A run that takes longer than this is stopped.
RUN_TIMEOUT = 900  # seconds


class ConversationGone(RuntimeError):
    """The conversation to resume isn't there (Claude Code deletes old ones)."""


@dataclass(frozen=True)
class Role:
    name: str  # its folder, and its MCP server's name (the prefix of its tools)
    url: str  # where the app serves its MCP server
    model: str


async def run(
    role: Role,
    prompt: str,
    conversation: str,
    resume: bool,
    headers: dict[str, str] | None = None,
) -> str:
    """Summon Claude to ``role`` with ``prompt``, in a new conversation with the
    id ``conversation`` or resuming it; returns what it said when it stopped.
    ``headers`` go with its every request to the role's server: a hero's seat
    knows its run by them.

    Raises RuntimeError when Claude Code isn't installed, fails or takes too
    long, and ConversationGone when the conversation to resume isn't there.
    Cancelling the call stops the run.
    """
    claude = shutil.which("claude")
    if claude is None:
        raise RuntimeError(
            "Claude Code isn't installed: the claude command isn't on PATH "
            "(see https://docs.claude.com/claude-code)"
        )
    folder = FOLDERS / role.name
    folder.mkdir(parents=True, exist_ok=True)
    # One file per run: several heroes' runs may start at once.
    config = folder / f"mcp-{uuid.uuid4().hex}.json"
    server: dict[str, object] = {"type": "http", "url": role.url}
    if headers:
        server["headers"] = headers
    config.write_text(json.dumps({"mcpServers": {role.name: server}}), encoding="utf-8")
    command = [
        claude,
        "-p",
        prompt,
        "--model",
        role.model,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(config),
        "--permission-mode",
        "dontAsk",
        "--allowedTools",
        f"mcp__{role.name}",
        "--output-format",
        "json",
        "--resume" if resume else "--session-id",
        conversation,
    ]
    process = subprocess.Popen(
        command,
        cwd=folder,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        out, err = await asyncio.to_thread(process.communicate, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise RuntimeError(f"Claude took longer than {RUN_TIMEOUT}s") from None
    except asyncio.CancelledError:
        process.kill()
        raise
    finally:
        config.unlink(missing_ok=True)
    if resume and "No conversation found" in err:
        raise ConversationGone(err.strip())
    return _report(role, conversation, process.returncode, out, err)


def _report(role: Role, conversation: str, code: int, out: str, err: str) -> str:
    """Log the run, and return what Claude said, or raise why it failed."""
    try:
        result = json.loads(out)
    except json.JSONDecodeError:
        result = {}
    said = str(result.get("result") or err.strip() or out.strip())[-2000:]
    game_log.record(
        f"Claude ({role.model}) as the {role.name}",
        {
            "conversation": conversation,
            "said": said,
            "took": f"{result.get('num_turns', '?')} turns, "
            f"{(result.get('duration_ms') or 0) / 1000:.0f}s, "
            f"${result.get('total_cost_usd') or 0:.2f}",
        },
    )
    if code != 0 or result.get("is_error"):
        raise RuntimeError(f"Claude stopped with an error: {said}")
    return said
